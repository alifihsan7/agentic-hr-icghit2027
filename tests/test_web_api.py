"""Uji API web (FastAPI TestClient) pada raw data sintetis dari tests.test_orchestrator. Agen diganti fungsi palsu dan
klien model palsu disuntikkan lewat create_app, jadi .env tidak dibaca."""
import json
import os
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

from agentic_ds.common.human_cooperate import DecisionLog
from tests.fake_llm import FakeProvider
from agentic_ds.orchestrator import agents as ag
from agentic_ds.orchestrator import gates
from agentic_ds.orchestrator import lock as lk
from agentic_ds.web import preset
from agentic_ds.web.views import to_json
from tests.test_orchestrator import fake_retention, make_raw

try:
    from fastapi.testclient import TestClient
    from agentic_ds.web.api import create_app
except ImportError:                                    # paket opsional: pip install -e ".[web]"
    TestClient = None
LOCAL = "http://127.0.0.1"                             # server hanya menerima Host lokal


def setUpModule():
    warnings.simplefilter("ignore", RuntimeWarning)


@unittest.skipIf(TestClient is None, "fastapi belum terpasang")
class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)       # koneksi SQLite menahan berkas di Windows
        self.root = Path(self.tmp.name)
        make_raw(self.root / "raw")
        self.out, self.hc = self.root / "out", self.root / "hc.jsonl"
        self.app = create_app(client_factory=lambda name, d, limits: FakeProvider([]))
        self.client = TestClient(self.app, base_url=LOCAL)
        self.manager = self.app.state.manager

    def tearDown(self):
        self.tmp.cleanup()

    def values(self, **extra):
        return {"mode": "from_raw", "raw_dir": str(self.root / "raw"), "locked_dir": None, "output_dir": str(self.out),
                "hc_log": str(self.hc), "hc_kind": "manual_test", "max_rounds": 2, "agents": [], "memory_path": None, "hr_request": None, **extra}

    def start(self, **extra):
        r = self.client.post("/api/runs", json=self.values(**extra))
        self.assertEqual(r.status_code, 200, r.text)
        self.thread = r.json()["thread"]
        return self.state()

    def state(self):
        self.assertTrue(self.manager.join(self.thread))
        r = self.client.get(f"/api/runs/{self.thread}", params={"output_dir": str(self.out)})
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()

    def answer(self, body):
        return self.client.post(f"/api/runs/{self.thread}/answer", params={"output_dir": str(self.out)}, json=body)


class TestStart(Base):
    def test_config(self):
        c = self.client.get("/api/config").json()
        self.assertEqual(c["stage_agents"]["stage3_enrichment"], ["enrichment"])
        self.assertNotIn("trends", c)
        self.assertEqual({t["dataset"] for t in c["memory_templates"]}, {"retention", "development"})   # tiap templat memakai analisis tetap
        stagnation = next(t for t in c["memory_templates"] if t["key"] == "development_stagnation")
        self.assertEqual([(f["name"], f["choices"], f["range"]) for f in stagnation["fields"]],
                         [("stagnation", ["YearsSinceLastPromotion", "YearsInCurrentRole"], None), ("years", None, [1, 15])])
        program = next(t for t in c["memory_templates"] if t["key"] == "development_program")
        self.assertEqual(program["fields"][0]["choices"], ["targeted_training", "promotion_readiness", "job_rotation", "mentoring",
                                                             "stretch_assignment", "certification_support"])
        self.assertNotIn("decision_help", c)                          # keterangan pilihan dikirim bersama gerbang (options)
        self.assertEqual({t["point"] for t in c["memory_templates"]}, {"HC1", "HC2"})
        from agentic_ds.stages.stage6_analytics.retention_programs import PROGRAMS
        self.assertEqual([p["id"] for p in c["programs"]], list(PROGRAMS))                   # tiap program katalog punya label
        workload = next(p for p in c["programs"] if p["id"] == "workload_review")
        self.assertEqual((workload["name"], workload["columns"], workload["supporting_only"]),
                         ("Tinjauan beban kerja", ["OverTime", "BusinessTravel", "WorkLifeBalance"], False))
        self.assertEqual([p["id"] for p in c["programs"] if p["supporting_only"]], ["achievement_recognition"])
        model = next(t for t in c["memory_templates"] if t["key"] == "analytics_model")
        self.assertEqual(model["fields"][0]["choices"], ["logistic_regression", "random_forest", "gradient_boosting"])

    def test_problems_block_start(self):
        bad = self.values(raw_dir=str(self.root / "missing"), hc_log="")
        problems = self.client.post("/api/check", json=bad).json()["problems"]
        self.assertTrue(any("raw_dir must be an existing folder" in p for p in problems), problems)
        self.assertIn("Human Cooperate log path is empty", problems)
        r = self.client.post("/api/runs", json=bad)
        self.assertEqual(r.status_code, 422)
        self.assertFalse((self.out / "ui_runs.jsonl").exists())
        self.assertIn("unknown agents", " ".join(self.client.post("/api/check", json=self.values(agents=["enrichment_development"])).json()["problems"]))

    def test_foreign_host_is_refused(self):
        foreign = TestClient(self.app, base_url="http://attacker.example")          # DNS rebinding: Host bukan alamat lokal
        self.assertEqual(foreign.get("/api/config").status_code, 400)
        self.assertEqual(foreign.post("/api/runs", json=self.values()).status_code, 400)
        self.assertFalse((self.out / "ui_runs.jsonl").exists())
        self.assertEqual(TestClient(self.app, base_url="http://localhost:8000").get("/api/config").status_code, 200)

    def test_check_reports_loops_for_the_ceiling(self):
        loops = self.client.post("/api/check", json=self.values(sizes={"retention": 270}, matches_file="m.json")).json()["loops"]
        self.assertEqual((loops["enrichment"], loops["analytics"], loops["validation"]), (1 + 1, 2 + 9 + 2, 1))     # program retensi kini di Analytics (S7); + 2 blok individu Development

    def test_missing_provider_blocks_agents(self):
        plain = create_app()
        with mock.patch("agentic_ds.common.llm.model_settings", side_effect=RuntimeError("LLM_MODEL is not set (.env)")):
            problems = TestClient(plain, base_url=LOCAL).post("/api/check", json=self.values(agents=["validation"])).json()["problems"]
        self.assertTrue(any("Penyedia model belum siap" in p for p in problems), problems)

    def test_preset_in_config(self):
        f = self.root / "preset.json"
        f.write_text(json.dumps({"hc_kind": "manual_test", "agents": ["enrichment"]}), encoding="utf-8")
        with mock.patch.dict(os.environ, {preset.ENV: str(f)}):
            c = self.client.get("/api/config").json()
        self.assertEqual((c["preset"]["agents"], c["preset_problems"], c["preset_path"]), (["enrichment"], [], str(f)))
        f.write_text(json.dumps({"agents": ["nope"]}), encoding="utf-8")
        with mock.patch.dict(os.environ, {preset.ENV: str(f)}):
            c = self.client.get("/api/config").json()
        self.assertEqual((c["preset"], c["preset_problems"]), ({}, ["unknown agent: nope"]))


class TestFlow(Base):
    def test_retry_failed_node(self):
        from agentic_ds.orchestrator import graph as orchestrator_graph
        original, failures = orchestrator_graph.gate_text, []

        def failing_once(state, point):
            if point == "HC2" and not failures:
                failures.append(point)
                raise KeyError("gate text failed")
            return original(state, point)
        retry = lambda: self.client.post(f"/api/runs/{self.thread}/retry", params={"output_dir": str(self.out)})
        with mock.patch.object(orchestrator_graph, "gate_text", failing_once):
            s = self.start()
            self.assertEqual(retry().status_code, 409)                                # menunggu di HC1: tidak ada node galat
            self.assertEqual(self.answer({"decision": "approve", "reason": ""}).status_code, 200)
            s = self.state()
            self.assertEqual((s["gate"], s["next"], s["can_retry"]), (None, ["hc2"], True))
            self.assertIn("gate text failed", s["error"])
            self.assertEqual(retry().status_code, 200)
            s = self.state()
        self.assertEqual((s["gate"]["point"], s["error"], s["can_retry"]), ("HC2", None, False))
        self.assertEqual([r["id"] for r in DecisionLog(self.hc).all()], ["HC1-001"])          # HC1 tidak diulang
        self.assertEqual(self.client.post("/api/runs/nope/retry", params={"output_dir": str(self.out)}).status_code, 404)

    def test_full_run_without_agents(self):
        s = self.start()
        self.assertEqual((s["gate"]["point"], s["running"], s["record"]["hc_kind"]), ("HC1", False, "manual_test"))
        self.assertEqual({x["node"]: x["state"] for x in s["steps"]}["hc1"], "wait")
        r = self.answer({"decision": "revise", "reason": ""})                 # alasan wajib: ditolak, gerbang tidak dipanggil
        self.assertEqual(r.status_code, 422)
        self.assertEqual(DecisionLog(self.hc).all(), [])
        ask = lambda: self.client.post(f"/api/runs/{self.thread}/ask", params={"output_dir": str(self.out)},
                                       json={"analysis": "retention", "question": "Kenapa?"})
        r = ask()
        self.assertEqual(r.status_code, 409)
        self.assertIn("gerbang HC2", r.text)                                              # di HC1 belum boleh bertanya
        self.assertEqual(self.answer({"decision": "approve", "reason": ""}).status_code, 200)
        s = self.state()
        self.assertEqual((s["gate"]["point"], s["asking"]), ("HC2", False))
        r = ask()
        self.assertEqual(r.status_code, 409)
        self.assertIn("tidak berjalan", r.text)                                           # alur tanpa agen Analytics
        self.manager.asking.add(self.thread)                                              # pertanyaan sedang dijawab
        self.assertEqual(self.answer({"decision": "approve", "reason": ""}).status_code, 409)
        self.assertFalse(self.manager.resume(str(self.out), self.thread, [], {"decision": "approve", "reason": ""}))
        self.manager.asking.discard(self.thread)
        q = self.client.get(f"/api/runs/{self.thread}/questions", params={"output_dir": str(self.out)}).json()
        self.assertEqual((q["questions"], q["remaining"], q["asking"]), ([], {}, False))
        self.assertEqual(self.answer({"decision": "approve", "reason": "uji alur"}).status_code, 200)
        s = self.state()
        self.assertEqual((s["gate"], s["values"]["status"], s["status_text"], s["can_retry"]), (None, "finished", "Alur selesai.", False))
        rows = DecisionLog(self.hc).all()
        self.assertEqual([(r["id"], r["decision"], r["kind"]) for r in rows], [("HC1-001", "approve", "manual_test"), ("HC2-001", "approve", "manual_test")])
        self.assertEqual(self.answer({"decision": "approve"}).status_code, 409)          # tidak ada gerbang yang menunggu
        insight = self.client.get(f"/api/runs/{self.thread}/insight", params={"output_dir": str(self.out)}).json()
        self.assertIn("Agen Analytics (fase Retention) tidak dijalankan", insight["retention"]["reason"])
        self.assertEqual(self.client.get(f"/api/runs/{self.thread}/insight.csv", params={"output_dir": str(self.out)}).status_code, 404)
        feedback = self.client.get(f"/api/runs/{self.thread}/feedback", params={"output_dir": str(self.out)}).json()
        self.assertEqual([d["id"] for d in feedback["decisions"]], ["HC1-001", "HC2-001"])
        runs = self.client.get("/api/runs", params={"output_dir": str(self.out)}).json()
        self.assertEqual([r["thread"] for r in runs], [self.thread])
        decisions = self.client.get("/api/decisions", params={"path": str(self.hc)}).json()
        self.assertEqual(len(decisions), 2)

    def test_cost_gate_then_features_and_locked(self):
        seen = {}

        def retention(settings, df, limits, out_dir, name, correction=None):
            seen.update(limits=limits)
            return fake_retention(settings, df, limits, out_dir, name)
        with mock.patch.object(ag, "retention_enrichment", retention):
            limits = {"enrichment": {"max_calls": 5, "max_tokens": 9999}}
            s = self.start(agents=["enrichment"], cost_gates=True, limits=limits)
            gate = s["gate"]
            self.assertEqual((gate["point"], gate["stage"], "size" in gate["plan"][0]), ("cost", "stage3_enrichment", False))
            for sizes in ({"development": 3}, {"retention": 12}):                                     # ukuran program bukan milik tahap 3 lagi
                self.assertEqual(self.answer({"approve": True, "reason": "", "limits": limits, "sizes": sizes}).status_code, 422)
            self.assertEqual(self.answer({"approve": False, "reason": ""}).status_code, 422)           # menghentikan alur wajib beralasan
            body = {"approve": True, "reason": "", "limits": {"enrichment": {"max_calls": 5, "max_tokens": 1234}}}
            self.assertEqual(self.answer(body).status_code, 200)
            s = self.state()
        self.assertEqual(seen["limits"], {"max_calls": 5, "max_tokens": 1234})
        self.assertEqual(sorted(f["name"] for f in s["gate"]["feature_proposals"]), ["promotion_stagnation", "relative_pay"])
        self.assertEqual(self.answer({"decision": "revise", "reason": "x", "features": ["nope"]}).status_code, 422)
        self.assertEqual(self.answer({"decision": "approve", "reason": "", "features": ["relative_pay"]}).status_code, 422)   # setuju = semua fitur
        self.assertEqual(self.answer({"decision": "revise", "reason": "satu fitur", "features": ["relative_pay"]}).status_code, 200)
        s = self.state()
        preview = self.client.get(f"/api/runs/{self.thread}/preview", params={"output_dir": str(self.out), "key": "data"})
        self.assertEqual(preview.status_code, 200)
        self.assertLessEqual(len(preview.json()), 15)
        self.assertEqual(self.client.get(f"/api/runs/{self.thread}/preview", params={"output_dir": str(self.out), "key": "nope"}).status_code, 404)
        review = self.client.get(f"/api/runs/{self.thread}/review", params={"output_dir": str(self.out)}).json()
        self.assertEqual({k: review[k] for k in ("risk_employees", "assumptions", "factors")}, {"risk_employees": [], "assumptions": [], "factors": []})
        hc1 = self.client.get(f"/api/runs/{self.thread}/hc1-review", params={"output_dir": str(self.out)}).json()   # isi tinjauan tetap sesudah dijawab
        self.assertEqual(sorted(f["name"] for f in hc1["feature_proposals"]), ["promotion_stagnation", "relative_pay"])
        self.assertEqual(s["values"]["approved"]["features"], ["relative_pay"])
        folders = self.client.get("/api/locked", params={"output_dir": str(self.out)}).json()
        self.assertEqual([f["name"] for f in folders], [self.thread])
        verify = self.client.get("/api/locked/verify", params={"folder": folders[0]["path"]}).json()
        self.assertEqual(verify["files"], {lk.DATA_FILE: "cocok", lk.SPEC_FILE: "cocok"})
        self.assertEqual(verify["manifest"]["approved_by"]["id"], "HC1-001")
        self.assertEqual(lk.verify(Path(folders[0]["path"]))["status"], lk.MATCH)

    def test_revision_chosen_at_hc2_reaches_insight(self):
        from agentic_ds.orchestrator import questions as qs
        original = [{"phase": "p1", "cluster": "B", "summary": "asli", "recommendations": [{"action": "lama"}]}]
        analytics = lambda *a, **k: {"agent": "analytics", "status": "finished", "steps": 1, "calls": 1, "tokens": 10,
                                     "recommendations": [dict(c) for c in original]}
        from tests.test_orchestrator import fake_development
        with mock.patch.object(ag, "retention_analytics", analytics), mock.patch.object(ag, "development_analytics", fake_development):
            self.start(agents=["analytics"])
            self.assertEqual(self.answer({"decision": "approve", "reason": ""}).status_code, 200)
            values = self.state()["values"]
        r = self.client.post(f"/api/runs/{self.thread}/ask", params={"output_dir": str(self.out)},
                             json={"analysis": "retention", "question": "Perbaiki.", "kind": "edit"})
        self.assertEqual(r.status_code, 409)
        self.assertIn("jenis harus", r.text)                                               # jenis diteruskan ke pemeriksa
        body = {"decision": "revise", "reason": "pakai revisi", "revisions": ["Q-001"]}
        r = self.answer(body)
        self.assertEqual(r.status_code, 422)
        self.assertIn("unknown revisions", r.text)                                         # belum ada revisi
        f = qs.questions_path(values)
        f.parent.mkdir(parents=True, exist_ok=True)
        revised = {"phase": "p1", "cluster": "B", "summary": "revisi", "recommendations": [{"action": "baru"}]}
        f.write_text(json.dumps({"id": "Q-001", "kind": "revision", "analysis": "retention", "status": "revised", "recommendations": [revised],
                                 "calls": 1, "tokens": 5}) + "\n", encoding="utf-8")
        self.assertEqual(self.answer({**body, "decision": "approve"}).status_code, 422)     # revisi hanya dengan koreksi
        self.assertEqual(self.answer(body).status_code, 200)
        s = self.state()
        result = s["values"]["agent_results"]["analytics"]["phases"]["retention"]
        self.assertEqual(([c["summary"] for c in result["recommendations"]], result["stage6_recommendations"], result["revision"]),
                         (["revisi"], original, "Q-001"))
        self.assertEqual(s["values"]["decisions"]["HC2"]["revisions"], ["Q-001"])
        hc2 = DecisionLog(self.hc).all()[-1]
        self.assertEqual((hc2["decision"], hc2["impact"]), ("revise", "rekomendasi revisi dipakai: Q-001"))
        insight = self.client.get(f"/api/runs/{self.thread}/insight", params={"output_dir": str(self.out)}).json()
        self.assertEqual([c["summary"] for c in insight["retention"]["cells"]], ["revisi"])

    def test_answer_while_running_is_refused(self):
        s = self.start()
        self.assertEqual(s["gate"]["point"], "HC1")
        with mock.patch.object(self.manager, "running", return_value=True):
            r = self.answer({"decision": "approve", "reason": ""})
            self.assertEqual(r.status_code, 409)
            busy = self.client.get(f"/api/runs/{self.thread}", params={"output_dir": str(self.out)}).json()
        self.assertEqual((busy["running"], busy["gate"]), (True, None))      # gerbang lama tidak ditampilkan selama berjalan
        self.assertEqual(DecisionLog(self.hc).all(), [])

    def test_unknown_run(self):
        self.assertEqual(self.client.get("/api/runs/nope", params={"output_dir": str(self.out)}).status_code, 404)
        self.assertEqual(self.client.post("/api/runs/nope/answer", params={"output_dir": str(self.out)}, json={}).status_code, 404)


@unittest.skipIf(TestClient is None, "fastapi belum terpasang")
class TestContextAnswer(unittest.TestCase):
    def test_hc1_context_rejection_is_checked_like_the_orchestrator(self):
        from agentic_ds.web.api import answer_problem
        gate = {"point": "HC1", "feature_proposals": [], "context": {"records": [{"department": "Sales", "job_role": "Manager"}]}}
        revise = {"decision": "revise", "reason": "konteks salah"}
        self.assertIsNone(answer_problem(gate, {**revise, "context_rejected": ["Sales|Manager"]}))
        self.assertIn("context_rejected must list", answer_problem(gate, {**revise, "context_rejected": ["Sales|Nope"]}))
        self.assertIn("context_rejected must list", answer_problem({**gate, "context": None}, {**revise, "context_rejected": ["Sales|Manager"]}))
        self.assertIn("choose revise", answer_problem(gate, {"decision": "approve", "reason": "", "context_rejected": ["Sales|Manager"]}))
        rework = {"decision": "rework", "reason": "ulang"}
        self.assertIn("rework is not available", answer_problem(gate, rework))                             # gerbang lama tanpa options
        self.assertIsNone(answer_problem({**gate, "options": gates.gate_options("HC1")}, rework))
        self.assertIn("rework is not available", answer_problem({**gate, "options": gates.gate_options("HC1", "rounds")}, rework))
        hc2 = {"point": "HC2", "options": gates.gate_options("HC2"), "phases": ["retention"]}
        self.assertIsNone(answer_problem(hc2, {**rework, "phases": ["retention"]}))
        self.assertIn("phases must list", answer_problem(hc2, {**rework, "phases": ["development"]}))


class TestMemoryEntry(Base):
    def test_entry_from_template(self):
        post = lambda body: self.client.post("/api/memory/entry", json=body)
        r = post({"key": "analytics_d", "fields": {"d": "0.4"}, "description": "Bukti tipis ditolak"})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual((r.json()["rule"], r.json()["agent"], r.json()["dataset"]), ({"kind": "d_minimum", "value": 0.4}, "analytics", "retention"))
        kt = post({"key": "kt_entity", "fields": {"column": "Age"}, "description": "Usia bukan entitas", "reason": "sensitif"})
        self.assertEqual((kt.json()["dataset"], kt.json()["reason"]), ("retention", "sensitif"))
        self.assertEqual(post({"key": "analytics_d", "fields": {"d": ""}, "description": "x"}).status_code, 422)
        self.assertEqual(post({"key": "analytics_d", "fields": {"d": "0.4"}, "description": " "}).status_code, 422)
        self.assertEqual(post({"key": "analytics_d", "fields": {"d": "abc"}, "description": "x"}).status_code, 422)
        self.assertEqual(post({"key": "nope", "fields": {}, "description": "x"}).status_code, 422)


class TestStatic(Base):
    def test_serves_build_without_leaving_the_folder(self):
        dist = self.root / "dist"
        (dist / "assets").mkdir(parents=True)
        (dist / "index.html").write_text("<p>index</p>", encoding="utf-8")
        (dist / "assets" / "app.js").write_text("x", encoding="utf-8")
        (self.root / "secret.txt").write_text("rahasia", encoding="utf-8")
        c = TestClient(create_app(static_dir=dist), base_url=LOCAL)
        self.assertEqual(c.get("/").text, "<p>index</p>")
        self.assertEqual(c.get("/assets/app.js").text, "x")
        self.assertEqual(c.get("/riwayat").text, "<p>index</p>")
        self.assertNotIn("rahasia", c.get("/..%2Fsecret.txt").text)
        self.assertEqual(c.get("/api/nope").status_code, 404)


class TestSavedRuns(unittest.TestCase):
    def test_newest_first(self):
        from agentic_ds.common.memory import append_jsonl
        from agentic_ds.web import runs
        out = Path(tempfile.mkdtemp())
        for thread in ("a", "b"):
            append_jsonl(out / runs.RUNS_FILE, {"thread": thread})
        self.assertEqual([r["thread"] for r in runs.saved_runs(out)], ["b", "a"])
        self.assertEqual(runs.find_run(out, "a"), {"thread": "a"})


class TestStepStates(unittest.TestCase):
    def test_gate_decisions(self):
        from agentic_ds.web.views import step_states
        for decision, label in (("approve", "setuju"), ("revise", "setuju dengan koreksi"), ("rework", "koreksi")):
            with self.subTest(decision):
                states = step_states({"decisions": {"HC1": {"decision": decision}}}, None, [])
                self.assertEqual(states["hc1"], ("done", label))


class TestJson(unittest.TestCase):
    def test_to_json(self):
        import numpy as np
        import pandas as pd

        frame = pd.DataFrame({"a": [1, np.nan], "b": ["x", None]})
        self.assertEqual(to_json({"t": frame, "n": np.int64(3), "f": float("inf"), "p": Path("a"), "s": {1}}),
                         {"t": [{"a": 1.0, "b": "x"}, {"a": None, "b": None}], "n": 3, "f": None, "p": "a", "s": [1]})


if __name__ == "__main__":
    unittest.main()
