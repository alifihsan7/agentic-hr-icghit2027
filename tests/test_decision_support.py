"""Uji Decision Support: rekomendasi yang dinilai HR manager, pemeriksa keputusan, log, status tinjauan, dan API web."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from agentic_ds.common.memory import read_jsonl
from agentic_ds.orchestrator import decision_support as ds

CELL = {"phase": "phase_2_6-30", "cluster": "B", "n": 20, "exited": 5,
        "recommendations": [{"action": "Tinjau beban kerja", "evidence_columns": ["OverTime"]}, "bukan butir",
                            {"action": "Rencana karier", "evidence_columns": ["YearsSinceLastPromotion"]}]}
POSITION = {"level": "position", "subject": "Sales|Manager", "recommendations": [{"action": "Pelatihan sales_customer dan technical"}]}
PERSON = {"level": "individual", "subject": 58, "program": "targeted_training", "supporting_program": "mentoring",
          "recommendations": [{"action": "Ikuti pelatihan"}]}


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def values(self, decision="approve", kind="manual_test"):
        risk, programs = self.root / "risk.csv", self.root / "programs.csv"
        pd.DataFrame({"rank": [1, 2, 3], "EmployeeNumber": [7, 3, 9], "risk_score": [0.9, 0.8, 0.1], "cluster": ["B", "C", "A"],
                      "PerformanceRating": [3, 4, 4], "career_phase": ["phase_2_6-30"] * 3}).to_csv(risk, index=False)
        pd.DataFrame({"EmployeeNumber": [3, 7], "recommended_retention_program": ["workload_review", "culture_strengthening"],
                      "supporting_program": [None, "workload_review"], "program_reason": ["r3", "Perlu workload_review."], "evidence_columns": ["OverTime", "JobSatisfaction"],
                      "retention_focus": ["kurangi lembur", "tinjau kepuasan kerja"]}).to_csv(programs, index=False)
        phases = {"retention": {"agent": "analytics", "phase": "retention", "status": "finished", "risk_file": str(risk), "program_file": str(programs),
                                "recommendations": [CELL], "cluster_settings": {"model": "lr", "threshold": 0.685, "performance": "PerformanceRating"}},
                  "development": {"agent": "analytics", "phase": "development", "status": "finished", "recommendations": [POSITION, PERSON]}}
        return {"decisions": {"HC2": {"id": "HC2-004", "decision": decision, "reason": "x"}}, "hc_kind": kind, "files": {},
                "agent_results": {"analytics": {"agent": "analytics", "status": "finished", "phases": phases}}}


class TestUnits(Base):
    def test_all_four_parts(self):
        u = {x["key"]: x for x in ds.units(self.values())}
        self.assertEqual(list(u), ["retention_cell:phase_2_6-30|B", "retention_employee:7", "retention_employee:3",
                                   "development_position:Sales|Manager", "development_individual:58"])    # karyawan urut risiko
        self.assertEqual(u["retention_cell:phase_2_6-30|B"]["action"], "Tinjau beban kerja | Rencana karier")
        self.assertEqual((u["retention_employee:7"]["program"], u["retention_employee:7"]["action"]),
                         ("culture_strengthening + workload_review", "tinjau kepuasan kerja"))
        self.assertEqual(u["retention_employee:3"]["program"], "workload_review")
        self.assertIn("peringkat risiko 1, Kelompok B", u["retention_employee:7"]["title"])
        self.assertEqual(u["retention_cell:phase_2_6-30|B"]["title"], "Masa kerja 6-30 tahun · Kelompok B")
        self.assertEqual((ds.phase_text("phase_3_31-40"), ds.phase_text("lain")), ("Masa kerja 31-40 tahun", "lain"))
        self.assertEqual((u["development_position:Sales|Manager"]["title"], u["development_position:Sales|Manager"]["program"]), ("Sales · Manager", None))
        self.assertEqual(u["development_individual:58"]["program"], "targeted_training + mentoring")

    def test_only_after_hc2_passes(self):
        self.assertEqual(ds.units(self.values("rework")), [])
        self.assertEqual(ds.units({}), [])
        self.assertEqual(len(ds.units(self.values("revise"))), 5)


class TestLog(Base):
    def test_check(self):
        v, key = self.values(), "retention_employee:7"
        self.assertIn("harus salah satu", ds.check(v, key, "approve", ""))
        self.assertIn("tidak ada pada alur ini", ds.check(v, "retention_employee:9", "applied", ""))   # Cluster A tanpa program
        self.assertIn("tidak ada pada alur ini", ds.check(self.values("rework"), key, "applied", ""))
        for decision in ("modified", "rejected"):
            self.assertIn("catatan wajib", ds.check(v, key, decision, "  "))
            self.assertIsNone(ds.check(v, key, decision, "Hanya tim Sales."))
        self.assertIsNone(ds.check(v, key, "applied", ""))
        self.assertIn("paling panjang", ds.check(v, key, "applied", "a" * (ds.NOTE_LIMIT + 1)))
        self.assertIsNone(ds.check(v, key, "applied", "a" * ds.NOTE_LIMIT))

    def test_record_latest_wins_and_status(self):
        v = self.values()
        log = ds.DecisionSupportLog(self.root / "run" / ds.LOG_FILE)
        self.assertEqual(log.record(v, "retention_employee:7", "rejected", ""), {"accepted": False, "reason": ds.check(v, "retention_employee:7", "rejected", "")})
        self.assertFalse(log.path.exists())                                          # yang ditolak tidak ditulis
        self.assertEqual(log.record(v, "retention_employee:7", "applied", " ", "Bu Rina"), {"accepted": True, "id": "DS-001"})
        self.assertEqual(log.record(v, "retention_employee:7", "modified", " Hanya lembur dikurangi. "), {"accepted": True, "id": "DS-002"})
        self.assertEqual(log.record(v, "development_individual:58", "rejected", "Anggaran pelatihan habis."), {"accepted": True, "id": "DS-003"})
        rows = read_jsonl(log.path)
        self.assertEqual([(r["id"], r["decision"], r["hc2_id"], r["kind"]) for r in rows],
                         [("DS-001", "applied", "HC2-004", "manual_test"), ("DS-002", "modified", "HC2-004", "manual_test"),
                          ("DS-003", "rejected", "HC2-004", "manual_test")])
        self.assertEqual((rows[0]["by"], rows[1]["note"]), ("Bu Rina", "Hanya lembur dikurangi."))
        table = {r["key"]: r for r in ds.review_table(v, log)}
        self.assertEqual((table["retention_employee:7"]["review_status"], table["retention_employee:7"]["id"], table["retention_employee:7"]["by"]),
                         ("modified", "DS-002", ""))                                 # keputusan terbaru menang
        self.assertEqual(table["retention_cell:phase_2_6-30|B"]["review_status"], ds.NOT_REVIEWED)
        s = ds.summary(list(table.values()))
        self.assertEqual(s["retention_employee"], {"total": 2, "applied": 0, "modified": 1, "rejected": 0, "not_reviewed": 1})
        self.assertEqual(s["development_individual"], {"total": 1, "applied": 0, "modified": 0, "rejected": 1, "not_reviewed": 0})
        self.assertEqual(s["development_position"]["not_reviewed"], 1)
        frame = ds.export_frame(list(table.values()))
        self.assertEqual(list(frame.columns), ds.EXPORT_COLUMNS)
        self.assertEqual(len(frame), 5)

    def test_runtime_kind_default(self):
        v = self.values()
        del v["hc_kind"]
        log = ds.DecisionSupportLog(self.root / ds.LOG_FILE)
        log.record(v, "retention_employee:3", "applied")
        self.assertEqual(read_jsonl(log.path)[0]["kind"], "runtime")


try:
    from fastapi.testclient import TestClient
    from tests.test_web_api import Base as WebBase
except ImportError:
    WebBase = None


@unittest.skipIf(WebBase is None, "fastapi belum terpasang")
class TestApi(WebBase if WebBase else unittest.TestCase):
    def test_endpoints(self):
        self.start(agents=[])
        values = Base.values(self)
        params = {"output_dir": str(self.out)}
        url = f"/api/runs/{self.thread}/decision-support"
        self.assertEqual(self.client.get("/api/runs/nope/decision-support", params=params).status_code, 404)
        before = self.client.get(url, params=params).json()
        self.assertEqual((before["available"], before["rows"]), (False, []))        # alur ini belum melewati HC2
        self.assertEqual(self.client.post(url, params=params, json={"key": "retention_employee:7", "decision": "applied"}).status_code, 422)
        with mock.patch.object(self.manager, "snapshot", return_value=(values, None, ())):
            self.assertEqual(self.client.post(url, params=params, json={"key": "retention_employee:7", "decision": "rejected"}).status_code, 422)
            r = self.client.post(url, params=params, json={"key": "retention_employee:7", "decision": "rejected", "note": "Tidak sesuai.", "by": "HR"})
            self.assertEqual(r.json(), {"accepted": True, "id": "DS-001"})
            got = self.client.get(url, params=params).json()
            csv = self.client.get(url + ".csv", params=params)
        self.assertTrue(got["available"])
        self.assertEqual(got["summary"]["retention_employee"]["rejected"], 1)
        self.assertEqual(Path(got["log"]), self.out / self.thread / ds.LOG_FILE)
        self.assertEqual(csv.text.splitlines()[0], ",".join(ds.EXPORT_COLUMNS))
        self.assertIn("rejected,Tidak sesuai.,HR,DS-001", csv.text)
        self.assertIn("Pelatihan penjualan dan layanan pelanggan dan teknis", csv.text)         # kode di kalimat agen diberi label
        self.assertNotIn("sales_customer", csv.text)
        self.assertIn("Sales · Manager", csv.text)                                         # UTF-8 dinyatakan di header
        with mock.patch.object(self.manager, "snapshot", return_value=(values, None, ())):
            insight_csv = self.client.get(f"/api/runs/{self.thread}/insight.csv", params=params).text
        self.assertIn("Perlu Tinjauan beban kerja.", insight_csv)
        self.assertIn(",workload_review,", insight_csv)                                    # kolom kode program tetap kode


class TestReadable(unittest.TestCase):
    def test_codes_become_labels(self):
        from agentic_ds.web.labels import readable_text
        self.assertEqual(readable_text("Tambah pelatihan regulatory_compliance dan technical; program targeted_training."),
                         "Tambah pelatihan kepatuhan regulasi dan teknis; program Pelatihan terarah sesuai posisi.")
        self.assertEqual(readable_text("Biotechnical leadership_x career_velocity 0"), "Biotechnical leadership_x career_velocity 0")
        self.assertTrue(pd.isna(readable_text(float("nan"))))
        self.assertEqual(readable_text("OverTime Yes dan BusinessTravel Travel_Frequently; EnvironmentSatisfaction 2; work_flexibility_index low."),
                         "lembur dan sering perjalanan dinas; kepuasan lingkungan 2; indeks fleksibilitas kerja rendah.")
        self.assertEqual(readable_text("Lakukan promotion readiness review dan targeted training."), "Lakukan tinjauan kesiapan promosi dan pelatihan terarah.")
        self.assertEqual(readable_text("Lembur 0.52 vs 0.19, pendapatan 2749.87, gap 3.0, 1.470 karyawan, 12345.6789, versi 1.2.3, 0,15."),
                         "Lembur 0,52 vs 0,19, pendapatan 2749,87, gap 3,0, 1.470 karyawan, 12345,6789, versi 1.2.3, 0,15.")
        self.assertIsNone(readable_text(None))


def setUpModule():
    import warnings
    warnings.simplefilter("ignore", RuntimeWarning)
