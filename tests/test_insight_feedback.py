"""Uji Insight dan Feedback: hanya membaca state alur, catatan HC, dan berkas memori."""
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from agentic_ds.common.human_cooperate import DecisionLog
from agentic_ds.common.memory import Memory
from agentic_ds.orchestrator.feedback import build_feedback
from agentic_ds.orchestrator.insight import (analysis_assumptions, build_insight, factor_column, model_comparison, prioritized_factors, recommendation_items,
                                            review_data, risk_employees, risk_histogram)

CELL = {"phase": "phase_2_6-30", "cluster": "B", "n": 20, "exited": 5, "summary": "Ringkas.", "limits": "Asosiasi.",
        "recommendations": [{"action": "Tinjau beban kerja", "evidence_columns": ["OverTime", "JobSatisfaction"], "reason": "Lembur.",
                             "evidence_model_features": ["OverTime"]},
                            {"action": "Rencana karier", "evidence_columns": ["YearsSinceLastPromotion"], "reason": "Promosi lama."}, "bukan butir"]}

LR_METRICS = {"model": "lr", "imbalance": "class_weight", "threshold": "fixed_0.5", "features": 3, "recall": 0.5, "f1": 0.5, "precision": 0.5,
              "accuracy": 0.8, "roc_auc": 0.8, "pr_auc": 0.5}


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def values(self, decision="approve", **results):
        """`analytics=` adalah hasil fase Retention; dibungkus seperti ringkasan Analytics Agent di `agent_results`."""
        if "analytics" in results:
            results["analytics"] = {"agent": "analytics", "status": results["analytics"]["status"], "phases": {"retention": results["analytics"]}}
        return {"decisions": {"HC2": {"id": "HC2-001", "decision": decision, "reason": ""}}, "agent_results": results, "files": {}}


class TestInsight(Base):
    def risk_file(self):
        f = self.root / "risk.csv"
        pd.DataFrame({"rank": [1, 2, 3], "EmployeeNumber": [7, 3, 9], "risk_score": [0.9, 0.8, 0.1], "cluster": ["B", "C", "A"],
                      "PerformanceRating": [3, 4, 4], "career_phase": ["phase_1_0-5"] * 3}).to_csv(f, index=False)
        return str(f)

    def test_needs_passing_hc2(self):
        self.assertIn("belum", build_insight({})["reason"])
        self.assertIn("'rework'", build_insight(self.values("rework"))["reason"])          # agen masih merevisi, gerbang HC2 akan dibuka lagi
        self.assertTrue(build_insight(self.values("revise"))["available"])

    def test_agents_not_run_or_failed(self):
        ins = build_insight(self.values())
        self.assertIn("tidak dijalankan", ins["retention"]["reason"])
        self.assertIn("fase Development", ins["development"]["reason"])
        ins = build_insight(self.values(analytics={"status": "failed", "error": "model down"}))
        self.assertIn("galat: model down", ins["retention"]["reason"])

    def test_retention_without_clusters_keeps_recommendations(self):
        r = build_insight(self.values(analytics={"status": "finished", "risk_file": None, "recommendations": [CELL]}))["retention"]
        self.assertFalse(r["available"])
        self.assertIn("tidak membentuk cluster", r["reason"])
        self.assertEqual(len(r["items"]), 2)

    def test_retention_clusters_ranking_and_programs(self):
        programs = self.root / "retention_programs.csv"                      # berkas program fase Retention (S7), hanya karyawan B+C terpilih
        pd.DataFrame({"EmployeeNumber": [7], "recommended_retention_program": ["workload_review"], "supporting_program": ["flex"],
                      "program_reason": ["OverTime Yes."], "evidence_columns": ["OverTime"], "review_status": ["not_reviewed"],
                      "main_program_basis": ["OverTime = Yes"], "supporting_program_basis": [None],
                      "retention_focus": ["kurangi lembur"]}).to_csv(programs, index=False)
        v = self.values(analytics={"status": "finished", "risk_file": self.risk_file(), "recommendations": [CELL, {**CELL, "cluster": "C", "recommendations": CELL["recommendations"][1:]}],
                                             "cluster_settings": {"model": "logistic_regression", "threshold": 0.685, "performance": "PerformanceRating"},
                                             "hr_request": {"cluster": "B", "phase": None}, "program_file": str(programs)})
        v["files"]["data"] = str(self.root / "tidak_dibaca.csv")             # program tidak lagi dibaca dari data terkunci
        r = build_insight(v, top_n=2)["retention"]
        self.assertTrue(r["available"])
        self.assertEqual([(c["cluster"], c["n"], c["mean_risk_score"]) for c in r["clusters"]], [("A", 1, 0.1), ("B", 1, 0.9), ("C", 1, 0.8), ("D", 0, None)])
        self.assertEqual(list(r["top"]["EmployeeNumber"]), [7, 3])
        self.assertEqual(len(r["employees"]), 3)                                # karyawan tanpa baris data tetap tampil
        self.assertEqual(r["with_program"], 1)
        self.assertEqual(r["employees"].set_index("EmployeeNumber").loc[7, "supporting_program"], "flex")
        self.assertEqual(r["employees"].set_index("EmployeeNumber").loc[7, "program_reason"], "OverTime Yes.")
        self.assertEqual(r["employees"].set_index("EmployeeNumber").loc[7, "main_program_basis"], "OverTime = Yes")
        self.assertEqual(r["employees"].set_index("EmployeeNumber").loc[7, "retention_focus"], "kurangi lembur")     # tuas program (2026-12-04)
        pd.read_csv(programs).drop(columns="retention_focus").to_csv(programs, index=False)                         # berkas lama tanpa tuas
        old = build_insight(v, top_n=2)["retention"]
        self.assertEqual((old["with_program"], "retention_focus" in old["employees"].columns), (1, False))
        self.assertNotIn("evidence_columns", r["employees"].columns)
        self.assertTrue(pd.isna(r["employees"].set_index("EmployeeNumber").loc[3, "recommended_retention_program"]))
        self.assertEqual((len(r["items"]), r["model_feature_items"], r["hr_request"]["cluster"]), (3, 1, "B"))

    def test_cell_recommendation_for_every_employee(self):
        f = self.root / "risk.csv"
        pd.DataFrame({"rank": [1, 2, 3, 4], "EmployeeNumber": [7, 3, 9, 5], "risk_score": [0.9, 0.8, 0.7, 0.1], "cluster": ["B", "B", "C", "B"],
                      "PerformanceRating": [3, 3, 4, 3], "career_phase": ["phase_2_6-30", "phase_2_6-30", "phase_2_6-30", "phase_1_0-5"]}).to_csv(f, index=False)
        empty = {**CELL, "phase": "phase_1_0-5", "recommendations": ["bukan butir"]}              # sel tanpa tindakan
        r = build_insight(self.values(analytics={"status": "finished", "risk_file": str(f), "recommendations": [CELL, empty],
                                                           "cluster_settings": {"model": "lr", "threshold": 0.685, "performance": "PerformanceRating"}}))["retention"]
        cells = r["employees"].set_index("EmployeeNumber")["cell_recommendation"]
        self.assertEqual(cells.loc[7], "Tinjau beban kerja | Rencana karier")                    # sel phase_2 x B
        self.assertEqual(cells.loc[3], cells.loc[7])
        self.assertTrue(pd.isna(cells.loc[9]) and pd.isna(cells.loc[5]))                         # sel tanpa rekomendasi
        self.assertEqual(r["with_cell_recommendation"], 2)
        self.assertIn("cell_recommendation", r["top"].columns)

    def chart_values(self, labels=True):
        f, data = self.root / "risk.csv", self.root / "data.csv"
        pd.DataFrame({"EmployeeNumber": [7, 3, 9, 5], "risk_score": [1.0, 0.8, 0.05, 0.04], "cluster": ["B", "C", "A", "A"],
                      "PerformanceRating": [3, 4, 4, 4], "career_phase": ["phase_2_6-30", "phase_1_0-5", "phase_2_6-30", "phase_2_6-30"]}).to_csv(f, index=False)
        frame = pd.DataFrame({"EmployeeNumber": [5, 9, 3, 7], "Age": [30, 40, 50, 60]})       # urutan berbeda dari berkas risiko
        if labels:
            frame["Attrition"] = ["Yes", "No", "Yes", "No"]
        frame.to_csv(data, index=False)
        empty = {**CELL, "phase": "phase_1_0-5", "cluster": "C", "recommendations": ["bukan butir"]}
        v = self.values(analytics={"status": "finished", "risk_file": str(f), "recommendations": [{**CELL, "cluster": "A"}, empty],
                                   "cluster_settings": {"model": "lr", "threshold": 0.685, "performance": "PerformanceRating"}})
        v["files"]["data"] = str(data)
        return build_insight(v)["retention"]

    def test_chart_exit_counts_from_flow_data(self):
        r = self.chart_values()
        self.assertEqual([(c["cluster"], c["n"], c["exited"], c["exit_rate"]) for c in r["clusters"]],
                         [("A", 2, 1, 0.5), ("B", 1, 0, 0.0), ("C", 1, 1, 1.0), ("D", 0, 0, None)])
        self.assertNotIn("exited", r["employees"].columns)                    # label tidak masuk tabel peringkat dan unduhan
        no_label = self.chart_values(labels=False)
        self.assertEqual({(c["exited"], c["exit_rate"]) for c in no_label["clusters"]}, {(None, None)})
        self.assertEqual(no_label["histogram"][-1]["n"], 1)

    def test_chart_cell_map_covers_every_cell(self):
        r = self.chart_values()
        cells = {(c["phase"], c["cluster"]): c for c in r["cell_map"]}
        self.assertEqual([k[0] for k in cells][::4], ["phase_1_0-5", "phase_2_6-30"])          # urutan fase karier, bukan urutan data
        self.assertEqual(len(cells), 8)
        self.assertEqual((cells["phase_2_6-30", "A"]["n"], cells["phase_2_6-30", "A"]["exited"], cells["phase_2_6-30", "A"]["has_recommendation"]), (2, 1, True))
        self.assertEqual((cells["phase_1_0-5", "C"]["n"], cells["phase_1_0-5", "C"]["has_recommendation"]), (1, False))   # sel tanpa tindakan
        self.assertEqual((cells["phase_1_0-5", "A"]["n"], cells["phase_1_0-5", "A"]["exit_rate"]), (0, None))
        self.assertEqual(r["min_cell"], 15)
        b = r["turnover_benchmark"]
        exited = [c["exited"] for c in r["cell_map"] if c["exited"] is not None]
        self.assertEqual(b["internal_percent"], round(100 * sum(exited) / sum(c["n"] for c in r["cell_map"] if c["exited"] is not None), 1))
        self.assertEqual((b["percent"], b["median_percent"]), (12.3, 10.0))
        self.assertIn("Mercer", b["source"])
        self.assertIn("pembanding kasar", b["note"])

    def test_review_before_hc2(self):
        r = self.chart_values()                                         # menulis risk.csv dan data.csv
        programs = self.root / "development_programs.csv"
        pd.DataFrame({"EmployeeNumber": [58, 264], "job_position": ["R&D|Research Director", "Sales|Manager"]}).to_csv(programs, index=False)
        v = self.values(analytics={"status": "finished", "risk_file": str(self.root / "risk.csv"), "recommendations": [{**CELL, "cluster": "A"}],
                                   "cluster_settings": {"model": "lr", "threshold": 0.685, "performance": "PerformanceRating"},
                                   "model_results": [LR_METRICS], "cluster_model_metrics": LR_METRICS})
        v["agent_results"]["analytics"]["phases"]["development"] = {"agent": "analytics", "phase": "development", "status": "finished",
                                                                    "program_file": str(programs)}
        v["files"]["data"] = str(self.root / "data.csv")
        del v["decisions"]                                              # HC2 belum diputuskan
        review = review_data(v)
        self.assertEqual(review["cell_map"], r["cell_map"])
        self.assertEqual([c["n"] for c in review["clusters"]], [2, 1, 1, 0])
        self.assertEqual((review["positions"], review["min_cell"]), ({58: "R&D|Research Director", 264: "Sales|Manager"}, 15))
        self.assertEqual([(m["model"], m["used"]) for m in review["models"]], [("lr", True)])
        self.assertEqual(review_data({}), {"cell_map": [], "clusters": [], "min_cell": 15, "positions": {}, "risk_employees": [], "assumptions": [],
                                           "factors": [], "models": []})

    def test_histogram_edges(self):
        scored = pd.DataFrame({"risk_score": [0.0, 0.0499, 0.05, 0.35, 0.999, 1.0], "exited": [0, 1, 1, 0, 1, 1]})
        h = risk_histogram(scored)
        self.assertEqual(len(h), 20)
        self.assertEqual((h[0]["start"], h[0]["end"], h[-1]["end"]), (0.0, 0.05, 1.0))
        self.assertEqual([(i, b["n"], b["exited"]) for i, b in enumerate(h) if b["n"]], [(0, 2, 1), (1, 1, 1), (7, 1, 0), (19, 2, 2)])

    def test_items_flatten_cells(self):
        items = recommendation_items([CELL])
        self.assertEqual(list(items["action"]), ["Tinjau beban kerja", "Rencana karier"])
        self.assertEqual(list(items["evidence_columns"]), ["OverTime, JobSatisfaction", "YearsSinceLastPromotion"])
        self.assertEqual(list(items["model_features"]), ["OverTime", ""])
        self.assertEqual(list(items["exited"]), [5, 5])


class TestDevelopmentInsight(Base):
    def test_priority_and_recommendations_split_by_level(self):
        recs = [{"level": "position", "subject": "Sales|Manager"}, {"level": "individual", "subject": 12}, {"level": "individual", "subject": 15}]
        dev = {"status": "finished", "recommendations": recs, "priority_counts": {"high": 2, "medium": 5, "low": 9},
               "stagnation_threshold": {"YearsSinceLastPromotion": 3, "YearsInCurrentRole": 7}}
        values = {"decisions": {"HC2": {"id": "HC2-001", "decision": "approve", "reason": ""}}, "files": {},
                  "agent_results": {"analytics": {"agent": "analytics", "status": "finished", "phases": {"development": dev}}}}
        d = build_insight(values)["development"]
        self.assertEqual(([x["subject"] for x in d["position"]], [x["subject"] for x in d["individual"]], d["priority_counts"]["high"]),
                         (["Sales|Manager"], [12, 15], 2))
        self.assertEqual(d["stagnation_threshold"]["YearsInCurrentRole"], 7)
        self.assertEqual(d["positions"], {})                                         # tanpa berkas program
        programs = self.root / "development_programs.csv"
        pd.DataFrame({"EmployeeNumber": [12, 15], "job_position": ["Sales|Manager", "R&D|Research Scientist"]}).to_csv(programs, index=False)
        dev["program_file"] = str(programs)
        self.assertEqual(build_insight(values)["development"]["positions"], {12: "Sales|Manager", 15: "R&D|Research Scientist"})
        values["agent_results"]["analytics"]["phases"]["development"] = {"status": "failed", "error": "model down"}
        self.assertIn("galat: model down", build_insight(values)["development"]["reason"])


class TestReviewPanels(Base):
    """Bahan panel HC2 untuk data scientist: asumsi analisis, faktor yang diprioritaskan, dan karyawan berisiko yang diberi program."""

    def phases(self, retention=None, development=None):
        phases = {k: {"agent": "analytics", "phase": k, "status": "finished", **v} for k, v in (("retention", retention), ("development", development)) if v is not None}
        return {"agent_results": {"analytics": {"agent": "analytics", "status": "finished", "phases": phases}}, "files": {}}

    def test_assumptions_from_state(self):
        v = self.phases(retention={"cluster_settings": {"model": "logistic_regression", "threshold": 0.685, "performance": "PerformanceRating"},
                                   "models_trained": ["logistic_regression", "random_forest"], "requested": 30, "memory_applied": 2,
                                   "cluster_model_metrics": {"roc_auc": 0.8164, "recall": 0.558, "f1": 0.538, "precision": 0.526}},
                        development={"stagnation_threshold": {"YearsSinceLastPromotion": 4, "YearsInCurrentRole": 7}, "min_position": 8,
                                     "priority_counts": {"high": 225, "medium": 718, "low": 527}, "individual_requested": 20})
        a = {(x["phase"], x["label"]): x for x in analysis_assumptions(v)}
        model = a["retention", "Model skor risiko"]
        self.assertTrue(model["value"].startswith("logistic_regression, dipilih dari 2 model"))
        self.assertIn("ROC-AUC 0,816, recall 0,558, F1 0,538, presisi 0,526", model["value"])
        self.assertEqual(a["retention", "Ambang risiko tinggi"]["value"], "skor risiko >= 0,685")
        self.assertIn("HC2-001", a["retention", "Ambang risiko tinggi"]["source"])
        self.assertIn("D = kinerja rendah, risiko rendah", a["retention", "Cluster"]["value"])
        self.assertEqual(a["retention", "Minimum karyawan per sel"]["value"][:3], "15;")
        self.assertIn("30 karyawan Cluster B dan C", a["retention", "Karyawan yang diberi program retensi"]["value"])
        self.assertEqual(a["retention", "Aturan memori yang dipakai"]["value"], "2")
        bench = a["retention", "Pembanding turnover industri"]
        self.assertTrue(bench["value"].startswith("12,3% rata-rata turnover sukarela"))
        self.assertIn("2026 US Mercer Turnover Survey", bench["source"])
        stagnation = a["development", "Ambang stagnan"]
        self.assertEqual(stagnation["value"], "YearsSinceLastPromotion >= 4 tahun, YearsInCurrentRole >= 7 tahun")
        self.assertIn("memori", stagnation["source"])                                    # ambang bawaan 3 tahun diubah
        self.assertIn("(225 tinggi, 718 sedang, 527 rendah)", a["development", "Prioritas pengembangan"]["value"])
        self.assertEqual(a["development", "Minimum karyawan per posisi"]["value"], "8")
        self.assertTrue(a["development", "Karyawan yang diberi rekomendasi individu"]["value"].startswith("20 dari 225 karyawan prioritas tinggi"))
        self.assertEqual(a["development", "Aturan memori yang dipakai"]["value"], "0")

    def test_assumptions_defaults_and_missing(self):
        v = self.phases(retention={"cluster_settings": {"model": "lr", "threshold": 0.7, "performance": "PerformanceRating"}, "models_trained": ["lr"]},
                        development={})
        a = {(x["phase"], x["label"]): x for x in analysis_assumptions(v)}
        self.assertIn("metrik tidak tercatat", a["retention", "Model skor risiko"]["value"])          # alur lama tanpa metrik
        self.assertNotIn(("retention", "Karyawan yang diberi program retensi"), a)
        self.assertEqual(a["development", "Ambang stagnan"]["source"], "aturan kode")
        self.assertEqual(a["development", "Minimum karyawan per posisi"]["value"], "5")
        self.assertNotIn(("development", "Karyawan yang diberi rekomendasi individu"), a)
        failed = self.phases(retention={"status": "failed"})
        self.assertEqual(analysis_assumptions(failed), [])
        self.assertEqual(analysis_assumptions({}), [])

    def test_model_comparison(self):
        lr = {"model": "logistic_regression", "imbalance": "class_weight", "threshold": "from_training", "features": 30, "recall": 0.558, "f1": 0.538,
              "precision": 0.526, "accuracy": 0.85, "roc_auc": 0.816, "pr_auc": 0.6, "protocol": "cv"}
        lr_fixed = {**lr, "threshold": "fixed_0.5", "recall": 0.7}
        rf = {**lr, "model": "random_forest", "recall": 0.588}
        v = self.phases(retention={"model_results": [lr_fixed, lr, rf], "cluster_model_metrics": lr})
        rows = model_comparison(v)
        self.assertEqual([(r["model"], r["threshold"], r["used"]) for r in rows],
                         [("logistic_regression", "fixed_0.5", False), ("logistic_regression", "from_training", True), ("random_forest", "from_training", False)])
        self.assertEqual(list(rows[0]), ["model", "imbalance", "threshold", "features", "recall", "f1", "precision", "accuracy", "roc_auc", "pr_auc", "used"])
        self.assertEqual(model_comparison(self.phases(retention={"cluster_model_metrics": lr})), [])          # alur lama
        self.assertEqual(model_comparison(self.phases(retention={"status": "failed", "model_results": [lr]})), [])

    def test_factor_column(self):
        cases = {"medians.TrainingTimesLastYear": "TrainingTimesLastYear", "job_level_ladder.2": "job_level_ladder", "overtime_yes": "OverTime",
                 "travels_frequently": "BusinessTravel", "external_context.key_competencies": "external_context.key_competencies",
                 "typical_education": "external_context.typical_education", " JobSatisfaction ": "JobSatisfaction", "next_levels.within_position": "next_levels"}
        self.assertEqual({k: factor_column(k) for k in cases}, cases)

    def test_prioritized_factors(self):
        programs = self.root / "retention_programs.csv"
        pd.DataFrame({"EmployeeNumber": [7, 3], "evidence_columns": ["OverTime,BusinessTravel", "WorkLifeBalance"],
                      "main_program_basis": ["OverTime = Yes; BusinessTravel = Travel_Frequently", "WorkLifeBalance = 1"],
                      "supporting_program_basis": ["JobSatisfaction = 1; EnvironmentSatisfaction = 2", None]}).to_csv(programs, index=False)
        position = {"level": "position", "subject": "Sales|Manager", "recommendations": [
            {"action": "a", "evidence_columns": ["job_level_ladder", "job_level_ladder.2", "medians.TrainingTimesLastYear"]}]}
        person = {"level": "individual", "subject": 7, "program_basis": ["training_gap"], "supporting_program_basis": ["typical_education"],
                  "recommendations": [{"action": "b", "evidence_columns": ["TrainingTimesLastYear", "external_context.key_competencies"]}]}
        v = self.phases(retention={"recommendations": [CELL], "program_file": str(programs), "cluster_features": ["OverTime", "BusinessTravel"]},
                        development={"recommendations": [position, person]})
        rows = {r["column"]: r for r in prioritized_factors(v)}
        parts = lambda c: tuple(rows[c][k] for k in ("retention_cells", "retention_programs", "development_positions", "development_individuals",
                                                     "development_program_basis", "total"))
        self.assertEqual(parts("OverTime"), (1, 1, 0, 0, 0, 2))                    # bukti dan dasar program satu karyawan dihitung sekali
        self.assertEqual(parts("JobSatisfaction"), (1, 1, 0, 0, 0, 2))             # dasar program pendamping ikut
        self.assertEqual(parts("WorkLifeBalance"), (0, 1, 0, 0, 0, 1))
        self.assertEqual(parts("EnvironmentSatisfaction"), (0, 1, 0, 0, 0, 1))     # dasar program "A = 1; B = 2" dipisah titik koma
        self.assertEqual(parts("job_level_ladder"), (0, 0, 1, 0, 0, 1))            # dua kunci, satu kolom, satu butir
        self.assertEqual(parts("TrainingTimesLastYear"), (0, 0, 1, 1, 0, 2))
        self.assertEqual(parts("training_gap"), (0, 0, 0, 0, 1, 0))
        self.assertEqual(parts("external_context.typical_education"), (0, 0, 0, 0, 1, 0))
        self.assertEqual((rows["OverTime"]["model_feature"], rows["JobSatisfaction"]["model_feature"], rows["TrainingTimesLastYear"]["model_feature"]),
                         (True, False, None))                                       # Development tanpa model: tidak dinilai
        self.assertEqual((rows["OverTime"]["levers"], rows["WorkLifeBalance"]["levers"], rows["YearsSinceLastPromotion"]["levers"]),
                         (["kurangi lembur"], ["atur keseimbangan kerja-hidup", "tinjau beban kerja harian"], []))
        order = [r["column"] for r in prioritized_factors(v)]
        self.assertEqual(order[:4], ["JobSatisfaction", "OverTime", "TrainingTimesLastYear", "BusinessTravel"])   # total turun, lalu nama
        self.assertEqual(prioritized_factors(self.phases(retention={"status": "failed", "recommendations": [CELL]})), [])

    def test_risk_employees_ranked(self):
        risk = self.root / "risk.csv"
        pd.DataFrame({"rank": [1, 2, 3], "EmployeeNumber": [7, 3, 9], "risk_score": [0.9, 0.8, 0.1], "cluster": ["B", "C", "A"],
                      "PerformanceRating": [3, 4, 4], "career_phase": ["phase_1_0-5"] * 3}).to_csv(risk, index=False)
        programs = self.root / "retention_programs.csv"
        pd.DataFrame({"EmployeeNumber": [3, 7], "recommended_retention_program": ["workload_review", "culture_strengthening"],
                      "supporting_program": [None, "workload_review"], "program_reason": ["r3", "r7"], "evidence_columns": ["OverTime", "JobSatisfaction"],
                      "review_status": ["not_reviewed"] * 2, "retention_focus": ["kurangi lembur", "tinjau kepuasan kerja"]}).to_csv(programs, index=False)
        v = self.phases(retention={"risk_file": str(risk), "program_file": str(programs)})
        rows = risk_employees(v)
        self.assertEqual([(r["rank"], r["EmployeeNumber"], r["cluster"]) for r in rows], [(1, 7, "B"), (2, 3, "C")])
        self.assertEqual(list(rows[0]), ["rank", "EmployeeNumber", "risk_score", "cluster", "career_phase", "recommended_retention_program",
                                         "supporting_program", "retention_focus", "program_reason", "evidence_columns"])
        self.assertIsNone(rows[1]["supporting_program"])                           # NaN jadi None
        self.assertEqual(risk_employees(self.phases(retention={"risk_file": str(risk)})), [])
        self.assertEqual(risk_employees(self.phases(retention={"status": "failed", "risk_file": str(risk), "program_file": str(programs)})), [])


class TestFeedback(Base):
    def test_unavailable_before_any_gate(self):
        self.assertFalse(build_feedback({"hc_ids": []})["available"])
        self.assertFalse(build_feedback(None)["available"])

    def test_decisions_memory_and_applied(self):
        log = DecisionLog(self.root / "hc.jsonl")
        log.record(point="HC1", dataset="retention", subject="s", finding="f", decision="approve", reason="", kind="manual_test")
        log.record(point="HC2", dataset="retention", subject="s", finding="f", decision="revise", reason="perbaiki", kind="manual_test")
        mem = Memory(self.root / "memory.jsonl")
        ok = lambda e: None
        for source in ("HC2-002", "HC9-001"):
            mem.write(agent="kt", dataset="retention", category="kt_entity", rule={"kind": "entity_rejected", "column": "x"}, description="d",
                      decision="rejected", reason="r", author="human", check=ok, hc_source=source)
        mem.write(agent="kt", dataset="retention", category="kt_entity", rule={"kind": "entity_rejected", "column": "y"}, description="d",
                  decision="rejected", reason="r", author="human", check=ok, hc_source="HC2-002")
        mem.revoke("M-003", "salah", author="human")
        values = {"hc_ids": ["HC1-001", "HC2-002"], "hc_log": str(self.root / "hc.jsonl"), "memory_path": str(self.root / "memory.jsonl"),
                  "memory_written": [{"accepted": False, "reason": "too broad"}], "memory_revoked": [],
                  "agent_results": {"knowledge_transformation": {"memory_applied": 2}, "enrichment": {"status": "finished"},
                                    "analytics": {"memory_applied": 0}, "validation": {"status": "failed", "error": "x"}}}
        fb = build_feedback(values)
        self.assertEqual([(d["id"], d["decision"], d["reason"]) for d in fb["decisions"]], [("HC1-001", "approve", ""), ("HC2-002", None, None)])
        self.assertEqual([(e["id"], e["from_this_run"]) for e in fb["entries"]], [("M-001", True), ("M-002", False)])
        self.assertEqual((fb["from_this_run"], fb["memory_on"]), (1, True))
        self.assertEqual(fb["applied"], [                                       # semua agen yang berjalan, termasuk yang tanpa memori
            {"agent": "knowledge_transformation", "applied": 2, "note": ""},
            {"agent": "enrichment", "applied": None, "note": "agen ini tidak memakai memori Level 3"},
            {"agent": "analytics", "applied": 0, "note": ""},
            {"agent": "validation", "applied": None, "note": "agen gagal; penerapan memori tidak tercatat"}])
        self.assertEqual(fb["written"][0]["reason"], "too broad")

    def test_observations_marked_by_run(self):
        mem = Memory(self.root / "memory.jsonl")
        for agent, dataset, text in (("analytics", "retention", "lama"), ("analytics", "development", "posisi kecil"), ("knowledge_transformation", "retention", "x")):
            mem.record_observation(agent=agent, dataset=dataset, text=text)
        mem.write(agent="kt", dataset="retention", category="kt_entity", rule={"kind": "entity_rejected", "column": "x"}, description="d",
                  decision="rejected", reason="r", author="human", check=lambda e: None, hc_source="HC2-001")
        values = {"hc_ids": ["HC1-001"], "memory_path": str(self.root / "memory.jsonl"),
                  "agent_results": {"analytics": {"observations": ["M-002"]}, "knowledge_transformation": {"observations": ["M-003"]},
                                    "validation": {"status": "finished"}}}
        fb = build_feedback(values)
        self.assertEqual([(o["id"], o["agent"], o["dataset"], o["text"], o["status"], o["from_this_run"]) for o in fb["observations"]],
                         [("M-001", "analytics", "retention", "lama", "unverified", False), ("M-002", "analytics", "development", "posisi kecil", "unverified", True),
                          ("M-003", "knowledge_transformation", "retention", "x", "unverified", True)])
        self.assertEqual([e["id"] for e in fb["entries"]], ["M-004"])                    # observasi bukan entri aktif
        self.assertEqual(build_feedback({"hc_ids": ["HC1-001"]})["observations"], [])  # memori mati

    def test_memory_off_and_missing_log(self):
        fb = build_feedback({"hc_ids": ["HC1-001"], "hc_log": str(self.root / "none.jsonl")})
        self.assertFalse(fb["memory_on"])
        self.assertEqual(fb["entries"], [])
        self.assertEqual(fb["decisions"][0]["reason"], "catatan Human Cooperate tidak ditemukan")
        self.assertEqual(fb["decisions"][0]["point"], "HC1")


if __name__ == "__main__":
    unittest.main()
