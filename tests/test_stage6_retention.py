"""Uji tahap 6 Retention: data dari graf, model dengan fitur domain per lipatan, cluster, bukti, rekomendasi, memori, gerbang, loop (data sintetis, klien palsu)."""
import json
import os
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from agentic_ds.common import recommendation_checks as rc
from agentic_ds.common.llm import Response
from tests.fake_llm import FakeProvider
from agentic_ds.common.memory import Memory
from agentic_ds.stages.stage3_enrichment import enrichment as e
from agentic_ds.stages.stage5_knowledge_transformation import graph as R5
from agentic_ds.stages.stage6_analytics import retention as A
from tests.test_stage4_validation import preprocessed
from tests.test_stage5 import reference_graph

ROLES = {"Sales": ["Sales Executive", "Sales Representative"], "Research & Development": ["Research Scientist", "Laboratory Technician"],
         "Human Resources": ["Human Resources"]}
SPEC = [{"name": "relative_pay", "formula": "MonthlyIncome / (group_median(MonthlyIncome, JobLevel) + 1)"},
        {"name": "promotion_wait", "formula": "YearsSinceLastPromotion / (YearsAtCompany + 1)"}]


def setUpModule():
    warnings.simplefilter("ignore")


def locked(n=240, seed=1):
    """Data Retention terkunci sintetis; label berhubungan dengan lembur dan kepuasan kerja."""
    rng = np.random.default_rng(seed)
    d = preprocessed(n)
    k = len(d)
    d["JobRole"] = [ROLES[dep][i % len(ROLES[dep])] for i, dep in enumerate(d["Department"])]
    d["OverTime"] = rng.choice(["Yes", "No"], k, p=[0.35, 0.65])
    d["PerformanceRating"] = rng.choice([3, 4], k, p=[0.75, 0.25])
    d["JobSatisfaction"] = rng.integers(1, 5, k)
    d["StockOptionLevel"] = rng.integers(0, 4, k)
    d["DistanceFromHome"] = rng.integers(1, 30, k)
    z = -2.2 + 2.0 * (d["OverTime"] == "Yes") - 0.6 * (d["JobSatisfaction"] - 2.5)
    d["Attrition"] = np.where(rng.random(k) < 1 / (1 + np.exp(-z)), "Yes", "No")
    return e.enrich_rules(d)


DF = locked()
NODES, RELS = reference_graph(R5.graph_table(DF))                       # graf dari tabel masukan graf (pasangan jabatan)
LABELS = DF.set_index(A.ID)[A.LABEL]


def data(spec=None, **kw):
    return A.prepare_data(NODES, RELS, LABELS, list(DF.columns), spec, **kw)


def trained(spec=None, memory=None, request=None, **kw):
    t = A.AnalyticsTools(data(spec, **kw), request, memory)
    t.train_evaluate("logistic_regression")
    t.form_clusters("logistic_regression", A.APPROVED_THRESHOLD)
    return t


def biggest_cell(t):
    cells = pd.DataFrame({"p": t.d.table[A.PHASE], "c": t.clusters}).value_counts()
    return cells.index[0]


class TestPrepare(unittest.TestCase):
    def test_development_indicators_are_in_the_graph_but_not_model_features(self):
        df = e.development_indicators(DF)
        nodes, rels = reference_graph(R5.graph_table(df))
        d = A.prepare_data(nodes, rels, LABELS, list(df.columns))
        self.assertTrue(set(e.DEVELOPMENT_INDICATORS) <= set(d.table.columns))                 # dibaca fase Development dari graf
        self.assertFalse(set(e.DEVELOPMENT_INDICATORS) & set(d.features))
        self.assertEqual(d.features, data().features)                                         # fitur Retention tidak berubah

    def test_table_comes_from_the_graph_in_locked_order(self):
        d = data()
        allowed = [c for c in DF.columns if c not in A.FORBIDDEN or c == A.ID]
        self.assertEqual(list(d.table.columns), allowed + [R5.POSITION] + list(A.DERIVED))       # pasangan jabatan dari graf, di luar urutan data
        self.assertNotIn(R5.POSITION, d.features)
        expected = DF.sort_values(A.ID).reset_index(drop=True)[allowed]
        pd.testing.assert_frame_equal(d.table[allowed], expected, check_dtype=False)
        self.assertEqual(d.features, [c for c in allowed if c != A.ID])
        self.assertTrue((d.y == (LABELS.reindex(expected[A.ID]).values == "Yes")).all())
        self.assertEqual(d.table["overtime_yes"].sum(), (DF["OverTime"] == "Yes").sum())
        self.assertEqual(d.table["travels_frequently"].sum(), (DF["BusinessTravel"] == "Travel_Frequently").sum())
        self.assertEqual(d.phases, sorted(DF["career_phase"].unique()))
        self.assertEqual((d.feature_spec, d.vocab, d.threshold, d.hc2_approved), ([], None, A.APPROVED_THRESHOLD, False))

    def test_labels_follow_employee_number_not_row_order(self):
        shuffled = LABELS.sample(frac=1, random_state=3)
        d = A.prepare_data(NODES, RELS, shuffled, list(DF.columns))
        self.assertTrue((d.y == (LABELS.reindex(d.table[A.ID]).values == "Yes")).all())
        self.assertEqual(int(d.y.sum()), int((DF[A.LABEL] == "Yes").sum()))

    def test_domain_features(self):
        d = data(SPEC)
        self.assertEqual(d.domain_features, ["relative_pay", "promotion_wait"])
        self.assertIsNotNone(d.vocab)
        self.assertNotIn("career_phase", d.vocab.columns)
        with self.assertRaisesRegex(ValueError, "clash"):
            data([{"name": "MonthlyIncome", "formula": "JobLevel + 1"}])

    def test_rejects_missing_labels_and_forbidden_columns_in_the_graph(self):
        with self.assertRaisesRegex(ValueError, "1 employees without a label"):
            A.prepare_data(NODES, RELS, LABELS.drop(LABELS.index[0]), list(DF.columns))
        nodes = {u: {**v, "props": dict(v["props"])} for u, v in NODES.items()}
        nodes["main_reference|Employee|1"]["props"]["Gender"] = "Male"
        with self.assertRaisesRegex(ValueError, "Gender"):
            A.prepare_data(nodes, RELS, LABELS, list(DF.columns))

    def test_column_order_follows_the_locked_schema(self):
        order = list(reversed(DF.columns))
        self.assertEqual(A.prepare_data(NODES, RELS, LABELS, order).features[0], [c for c in order if c not in A.FORBIDDEN][0])
        self.assertIn("JobRole", A.prepare_data(NODES, RELS, LABELS, ["EmployeeNumber"]).features)     # kolom di luar skema tetap dibawa


class TestTrain(unittest.TestCase):
    def setUp(self):
        self.t = A.AnalyticsTools(data())

    def test_argument_problems(self):
        result = self.t.train_evaluate("svm", imbalance="smote", threshold="from_test")
        self.assertEqual(len(result["problems"]), 3)
        result = self.t.train_evaluate("logistic_regression", features=["Age", "Hobby", "JobLevel"])
        self.assertIn("GUARDRAIL: column 'Age' is forbidden", result["problems"][0])
        self.assertIn("column 'Hobby' is not available", result["problems"][1])
        self.assertEqual(self.t.rejections, [{"tool": "train_evaluate", "column": "Age", "role": "a feature", "reason": A.FORBIDDEN["Age"]}])
        self.assertIn("not available", self.t.train_evaluate("logistic_regression", features=["overtime_yes"])["problems"][0])

    def test_train_and_cache(self):
        r = self.t.train_evaluate("logistic_regression")
        self.assertTrue(r["accepted"])
        self.assertEqual((r["features"], r["domain_features"], r["threshold"]), (len(self.t.d.features), 0, "fixed_0.5"))
        self.assertGreater(r["roc_auc"], 0.6)
        self.assertNotIn("mean_threshold", r)
        self.assertEqual(len(self.t.scores["logistic_regression"]), len(DF))
        again = self.t.train_evaluate("logistic_regression")
        self.assertEqual((again["cached"], again["f1"]), (True, r["f1"]))
        subset = self.t.train_evaluate("logistic_regression", features=["OverTime", "JobSatisfaction"])
        self.assertEqual(self.t.model_features["logistic_regression"], ["JobSatisfaction", "OverTime"])
        self.assertNotEqual(subset["f1"], r["f1"])
        self.assertEqual(self.t.model_metrics["logistic_regression"]["f1"], subset["f1"])          # metrik ikut konfigurasi yang skornya dipakai
        self.t.train_evaluate("logistic_regression")
        self.assertEqual(self.t.model_features["logistic_regression"], sorted(self.t.d.features))     # cache tetap memperbarui skor terakhir
        self.assertEqual(self.t.model_metrics["logistic_regression"]["f1"], r["f1"])
        self.assertTrue(np.allclose(self.t.scores["logistic_regression"], self.t.results[("logistic_regression", "class_weight", "fixed_0.5", tuple(sorted(self.t.d.features)))]["scores"]))

    def test_threshold_from_training_and_imbalance(self):
        with mock.patch.object(A, "CV_REPEATS", 1):
            r = self.t.train_evaluate("logistic_regression", threshold="from_training")
            fixed = self.t.train_evaluate("logistic_regression")
        self.assertTrue(0.05 <= r["mean_threshold"] <= 0.95)
        self.assertNotEqual(r["mean_threshold"], 0.5)
        self.assertNotIn("mean_threshold", fixed)
        self.assertNotEqual((r["recall"], r["precision"]), (fixed["recall"], fixed["precision"]))          # ambang latih dipakai memprediksi
        self.assertEqual(r["roc_auc"], fixed["roc_auc"])                                                  # skor sama, hanya ambang berbeda
        plain = self.t.train_evaluate("logistic_regression", imbalance="none")
        self.assertNotEqual(plain["recall"], self.t.train_evaluate("logistic_regression")["recall"])

    def test_model_settings(self):
        self.assertEqual(A.MODELS["logistic_regression"](True).class_weight, "balanced")
        self.assertIsNone(A.MODELS["logistic_regression"](False).class_weight)
        rf = A.MODELS["random_forest"](True)
        self.assertEqual((rf.n_estimators, rf.min_samples_leaf, rf.random_state, rf.class_weight), (300, 3, 0, "balanced_subsample"))
        self.assertIsNone(A.MODELS["random_forest"](False).class_weight)
        self.assertEqual(A.MODELS["gradient_boosting"](True).random_state, 0)

    def test_gradient_boosting_uses_sample_weights(self):
        from sklearn.ensemble import GradientBoostingClassifier
        small = {**A.MODELS, "gradient_boosting": lambda weighted: GradientBoostingClassifier(n_estimators=5, random_state=0)}
        with mock.patch.dict(A.MODELS, small), mock.patch.object(A, "CV_REPEATS", 1):
            weighted = self.t.train_evaluate("gradient_boosting", features=["OverTime", "JobSatisfaction"])
            plain = self.t.train_evaluate("gradient_boosting", features=["OverTime", "JobSatisfaction"], imbalance="none")
        self.assertTrue(weighted["accepted"])
        self.assertGreater(weighted["recall"], plain["recall"])

    def test_same_result_twice(self):
        a = A.AnalyticsTools(data()).train_evaluate("logistic_regression")
        b = A.AnalyticsTools(data()).train_evaluate("logistic_regression")
        self.assertEqual(a, b)

    def test_domain_features_are_computed_inside_each_fold(self):
        t = A.AnalyticsTools(data(SPEC))
        refs = []
        real = e.compute_features

        def spy(spec, df, vocab, ref=None):
            refs.append((len(df), len(ref)))
            return real(spec, df, vocab, ref)
        with mock.patch.object(A.enrichment, "compute_features", side_effect=spy):
            r = t.train_evaluate("logistic_regression")
        self.assertEqual(r["domain_features"], 2)
        self.assertEqual(len(refs), 2 * A.CV_SPLITS * A.CV_REPEATS)
        self.assertTrue(all(ref < len(DF) for _, ref in refs))
        self.assertTrue(all(ref == size for (size, ref), (_, nxt) in zip(refs[::2], refs[1::2])))      # latih dihitung dari dirinya
        self.assertTrue(all(size < ref for size, ref in refs[1::2]))                                       # uji memakai acuan latih
        self.assertNotEqual(r["f1"], A.AnalyticsTools(data()).train_evaluate("logistic_regression")["f1"])
        only = t.train_evaluate("logistic_regression", features=["relative_pay", "OverTime"])
        self.assertEqual(only["domain_features"], 1)


class TestRankAndClusters(unittest.TestCase):
    def test_rank_quality(self):
        t = A.AnalyticsTools(data())
        self.assertIn("no train_evaluate", t.rank_quality("logistic_regression")["error"])
        t.train_evaluate("logistic_regression")
        r = t.rank_quality("logistic_regression")
        order = np.argsort(-t.scores["logistic_regression"], kind="stable")
        top = t.d.y[order][:int(round(len(DF) * 0.1))]
        self.assertEqual(r["ranking"]["top_10%"], {"n": len(top), "precision": round(float(top.mean()), 3),
                                                   "lift": round(float(top.mean() / t.d.y.mean()), 2), "recall_captured": round(float(top.sum() / t.d.y.sum()), 3)})
        self.assertEqual(list(r["ranking"]), ["top_5%", "top_10%", "top_20%", "top_30%"])

    def test_cluster_problems(self):
        t = A.AnalyticsTools(data())
        self.assertIn("no scores", t.form_clusters("logistic_regression", A.APPROVED_THRESHOLD)["problems"][0])
        t.train_evaluate("logistic_regression")
        self.assertIn("GUARDRAIL: column 'Age'", t.form_clusters("logistic_regression", A.APPROVED_THRESHOLD, "Age")["problems"][0])
        self.assertIn("may only be ['PerformanceRating']", t.form_clusters("logistic_regression", A.APPROVED_THRESHOLD, "JobSatisfaction")["problems"][0])
        self.assertIn("set by a human", t.form_clusters("logistic_regression", 0.5)["problems"][0])
        self.assertIn("must be a number", t.form_clusters("logistic_regression", "tinggi")["problems"][0])
        self.assertTrue(t.form_clusters("logistic_regression", A.APPROVED_THRESHOLD + 0.0004)["accepted"])
        self.assertIn("set by a human", t.form_clusters("logistic_regression", A.APPROVED_THRESHOLD + 0.005)["problems"][0])
        t.rejections.pop()
        self.assertEqual([r["role"] for r in t.rejections], ["performance", "parameter"])

    def test_clusters(self):
        t = trained()
        s, perf = t.scores["logistic_regression"], t.d.table["PerformanceRating"] >= 4
        risk = s >= A.APPROVED_THRESHOLD
        expected = np.select([perf & ~risk, ~perf & risk, perf & risk], ["A", "B", "C"], default="D")
        self.assertTrue((t.clusters.values == expected).all())
        result = t.form_clusters("logistic_regression", A.APPROVED_THRESHOLD)
        self.assertEqual(sum(c["n"] for c in result["clusters"].values()), len(DF))
        self.assertEqual(result["clusters"]["B"]["exited"], int(t.d.y[expected == "B"].sum()))
        self.assertEqual(t.cluster_settings, {"model": "logistic_regression", "threshold": A.APPROVED_THRESHOLD, "performance": "PerformanceRating"})
        t.cell_evidence(*biggest_cell(t))
        t.form_clusters("logistic_regression", A.APPROVED_THRESHOLD)
        self.assertEqual(t.evidence, {})                                               # cluster baru membuang bukti lama


class TestEvidence(unittest.TestCase):
    def setUp(self):
        self.t = trained()
        self.cell = biggest_cell(self.t)

    def test_errors_and_small_cells(self):
        self.assertIn("form_clusters first", A.AnalyticsTools(data()).cell_evidence(*self.cell)["error"])
        self.assertIn("phase must be", self.t.cell_evidence("phase_9", "A")["error"])
        self.assertIn("cluster must be", self.t.cell_evidence(self.cell[0], "E")["error"])
        cells = pd.DataFrame({"p": self.t.d.table[A.PHASE], "c": self.t.clusters}).value_counts()
        small = next((p, c) for p in self.t.d.phases for c in A.CLUSTERS if cells.get((p, c), 0) < A.MIN_CELL)
        result = self.t.cell_evidence(*small)
        self.assertEqual((result["enough_data"], result["n"]), (False, int(cells.get(small, 0))))
        self.assertIn("not have enough data", self.t.graph_cell_evidence(*small)["error"])

    def test_cell_evidence_values(self):
        phase, cluster = self.cell
        b = self.t.cell_evidence(phase, cluster)
        t, y = self.t.d.table, pd.Series(self.t.d.y)
        in_phase = t[t[A.PHASE] == phase]
        cell = in_phase[self.t.clusters[in_phase.index] == cluster]
        others = in_phase.drop(cell.index)
        self.assertEqual((b["n"], b["exited"], b["exited_in_phase"]), (len(cell), int(y[cell.index].sum()), int(y[in_phase.index].sum())))
        self.assertEqual(len(b["standing_out"]), 5)
        top = b["standing_out"][0]
        self.assertEqual(top[1], round(rc.cohen_d(cell[top[0]], others[top[0]]), 2))
        mean = float(cell[top[0]].mean())
        self.assertEqual(top[2], round(100 * mean, 1) if top[0] in A.DERIVED else round(mean, 2))
        self.assertTrue(all(abs(a[1]) >= abs(b_[1]) for a, b_ in zip(b["standing_out"], b["standing_out"][1:])))
        self.assertNotIn("PercentSalaryHike", [c for c, *_ in b["standing_out"]])
        self.assertEqual(len(b["phase_factors"]), 6)
        factor = b["phase_factors"][0]
        exited = in_phase[y[in_phase.index] == 1]
        mean = float(exited[factor[0]].mean())
        self.assertEqual(factor[2], round(100 * mean, 1) if factor[0] in A.DERIVED else round(mean, 2))
        self.assertEqual(self.t.evidence[self.cell], b)

    def test_standing_out_is_ranked_by_absolute_d_in_every_cell(self):
        t, checked = self.t.d.table, 0
        for phase in self.t.d.phases:
            for cluster in A.CLUSTERS:
                b = self.t.cell_evidence(phase, cluster)
                if not b["enough_data"]:
                    continue
                in_phase = t[t[A.PHASE] == phase]
                cell = in_phase[self.t.clusters[in_phase.index] == cluster]
                d = {c: rc.cohen_d(cell[c], in_phase.drop(cell.index)[c]) for c in A.EVIDENCE_COLUMNS if c not in A.ARTEFACT_COLUMNS}
                self.assertEqual([c for c, *_ in b["standing_out"]], sorted(d, key=lambda c: -abs(d[c]))[:5], (phase, cluster))
                checked += 1
        self.assertGreaterEqual(checked, 3)

    def test_artefact_columns_stay_out_of_the_cell_comparison(self):
        first = self.t.cell_evidence(*self.cell)["standing_out"][0][0]
        with mock.patch.object(A, "ARTEFACT_COLUMNS", {first}):
            b = self.t.cell_evidence(*self.cell)
        self.assertNotIn(first, [c for c, *_ in b["standing_out"]])

    def test_cell_size_boundary(self):
        n = self.t.cell_evidence(*self.cell)["n"]
        with mock.patch.object(A, "MIN_CELL", n):
            self.assertTrue(self.t.cell_evidence(*self.cell)["enough_data"])
        with mock.patch.object(A, "MIN_CELL", n + 1):
            self.assertFalse(self.t.cell_evidence(*self.cell)["enough_data"])

    def test_yes_no_columns_are_percent(self):
        b = self.t.cell_evidence(*self.cell)
        t = self.t.d.table
        in_phase = t[t[A.PHASE] == self.cell[0]]
        cell = in_phase[self.t.clusters[in_phase.index] == self.cell[1]]
        for column in A.DERIVED:
            self.assertEqual(A.level(column, cell), round(100 * float(cell[column].mean()), 1))
        self.assertEqual(A.level("MonthlyIncome", cell), round(float(cell["MonthlyIncome"].mean()), 2))
        self.assertIn("percent of employees", b["format"])

    def test_graph_cell_evidence(self):
        phase, cluster = self.cell
        self.assertIn("cell_evidence for this cell first", self.t.graph_cell_evidence(phase, cluster)["error"])
        self.t.cell_evidence(phase, cluster)
        t = self.t.d.table
        position = t["Department"] + "|" + t["JobRole"]
        in_cell = (self.t.clusters == cluster) & (t[A.PHASE] == phase)
        high = self.t.clusters.isin(["B", "C"])
        with mock.patch.object(A, "OVERREPRESENTED", 0.0), mock.patch.object(A, "GRAPH_MIN_EMPLOYEES", 1), mock.patch.object(A, "MAX_OVERREPRESENTED", 99):
            g = self.t.graph_cell_evidence(phase, cluster)
        self.assertEqual(set(g) - {"note"}, {"overrepresented_positions", "company_high_risk_percent", "employees_in_cell"})
        self.assertEqual((g["employees_in_cell"], g["company_high_risk_percent"]), (int(in_cell.sum()), round(100 * float(high.mean()), 1)))
        expected = []
        for pos, n in position[in_cell].value_counts().items():
            expected.append({"position": pos, "employees": int(n), "percent_of_cell": round(100 * n / in_cell.sum(), 1),
                             "percent_of_company": round(100 * (position == pos).mean(), 1),
                             "times_company_share": round(float((n / in_cell.sum()) / (position == pos).mean()), 1),
                             "position_high_risk_percent": round(100 * float(high[position == pos].mean()), 1)})
        expected.sort(key=lambda r: (-r["times_company_share"], r["position"]))
        self.assertEqual(g["overrepresented_positions"], expected)
        self.assertEqual(self.t.evidence[self.cell]["graph"], {k: v for k, v in g.items() if k not in ("employees_in_cell", "note")})

    def fake_positions(self, strong: bool):
        return fake_positions(self.t, self.cell, strong)

    def test_graph_minimum_maximum_and_two_thresholds(self):
        phase, cluster = self.cell
        self.t.cell_evidence(phase, cluster)
        tb = self.t.d.table
        in_cell = ((self.t.clusters == cluster) & (tb[A.PHASE] == phase)).values
        cell_ids = list(tb.loc[in_cell, "EmployeeNumber"])
        # empat posisi hanya ada di sel (6 orang tiap posisi) dan satu posisi kecil (4 orang); sisanya Alpha
        named = {e: name for name, ids in [(f"P{i}", cell_ids[6 * i: 6 * i + 6]) for i in range(4)] + [("Aaa", cell_ids[24:28])] for e in ids}
        fake = {int(e): {"Department": "Sales", "JobRole": named.get(e, "Alpha")} for e in tb["EmployeeNumber"]}
        self.t._position_cache = None
        with mock.patch.object(self.t.d.graph, "entities", side_effect=lambda e: fake[int(e)]):
            g = self.t.graph_cell_evidence(phase, cluster)
            shown = [r["position"] for r in g["overrepresented_positions"]]
            self.assertEqual(len(shown), A.MAX_OVERREPRESENTED)                      # paling banyak 3 posisi
            self.assertNotIn("Sales|Aaa", shown)                                     # di bawah 5 orang tidak ditampilkan walau urut abjad pertama
            top = g["overrepresented_positions"][0]["times_company_share"]
            self.assertGreaterEqual(top, A.STRONG_OVERREPRESENTED)
            with mock.patch.object(A, "STRONG_OVERREPRESENTED", top + 0.1):         # tampil (>= 1,5) tetapi tidak wajib (< ambang kuat)
                self.assertIsNotNone(self.t.graph_cell_evidence(phase, cluster)["overrepresented_positions"])
                self.assertIsNone(self.t.evidence[self.cell]["graph_strong"])

    def test_graph_thresholds_and_strong_signal(self):
        self.t.cell_evidence(*self.cell)
        with self.fake_positions(strong=True):
            g = self.t.graph_cell_evidence(*self.cell)
        top = g["overrepresented_positions"][0]
        self.assertEqual(top["position"], "Sales|Zeta")
        self.assertGreaterEqual(top["times_company_share"], A.STRONG_OVERREPRESENTED)
        self.assertEqual(self.t.evidence[self.cell]["graph_strong"], "Sales|Zeta")
        self.assertIn("must use overrepresented_positions", g["note"])
        self.assertTrue(all(r["employees"] >= A.GRAPH_MIN_EMPLOYEES and r["times_company_share"] >= A.OVERREPRESENTED for r in g["overrepresented_positions"]))
        self.t.cell_evidence(*self.cell)
        with self.fake_positions(strong=False):
            g = self.t.graph_cell_evidence(*self.cell)
        self.assertIsNone(self.t.evidence[self.cell]["graph_strong"])
        self.assertNotIn("must use", g["note"])
        self.assertTrue(all(r["times_company_share"] < A.STRONG_OVERREPRESENTED for r in g["overrepresented_positions"]))

    def test_graph_without_job_role_entity(self):
        cfg = {**R5.REFERENCE_CONFIG, "entities": {k: v for k, v in R5.REFERENCE_CONFIG["entities"].items() if k != "JobRole"}, "between": []}
        from agentic_ds.common import knowledge_graph as kg
        nodes, rels = kg.assemble(R5.graph_table(DF), cfg, "x")
        t = A.AnalyticsTools(A.prepare_data(nodes, rels, LABELS, list(DF.columns)))
        t.train_evaluate("logistic_regression")
        t.form_clusters("logistic_regression", A.APPROVED_THRESHOLD)
        b = t.cell_evidence(*self.cell)
        self.assertIn("no JobRole or Department entity", t.graph_cell_evidence(*self.cell)["error"])
        c0, c1 = b["standing_out"][0][0], b["standing_out"][1][0]
        recs = [{"action": "a", "evidence_columns": [c], "reason": "r"} for c in (c0, c1)]
        self.assertTrue(t.record_recommendation(*self.cell, f"Sales Executive di Research & Development, {b['n']} karyawan.", recs, "Asosiasi.")["accepted"])

    def test_get_cluster(self):
        self.assertIn("form_clusters first", A.AnalyticsTools(data()).get_cluster("B")["error"])
        self.assertIn("cluster must be", self.t.get_cluster("E")["error"])
        self.assertIn("phase must be", self.t.get_cluster("B", "phase_9")["error"])
        r = self.t.get_cluster("D")
        members = self.t.clusters == "D"
        self.assertEqual((r["n"], r["exited"]), (int(members.sum()), int(self.t.d.y[members.values].sum())))
        scores = [row[2] for row in r["top_10"]]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertEqual(len(r["top_10"]), 10)
        phase = self.t.d.phases[0]
        self.assertEqual(self.t.get_cluster("D", phase)["per_phase"], {phase: int((members & (self.t.d.table[A.PHASE] == phase)).sum())})
        self.assertEqual(len(self.t.cluster_lists[("D", None)]), r["n"])


def fake_positions(tools, cell, strong: bool):
    """Posisi palsu: sel terbesar terisi posisi 'Sales|Zeta' (langka di perusahaan bila strong), sisanya posisi lain."""
    phase, cluster = cell
    t = tools.d.table
    in_cell = ((tools.clusters == cluster) & (t[A.PHASE] == phase)).values
    k = int(in_cell.sum())
    cell_ids = list(t.loc[in_cell, "EmployeeNumber"])
    other = list(t.loc[~in_cell, "EmployeeNumber"])
    # strong: separuh sel Zeta, Zeta tidak ada di luar sel; lemah: Zeta dan Alpha berselang-seling di sel dan di luar sel (porsi sama)
    zeta = set(cell_ids[: k // 2]) if strong else set(cell_ids[::2]) | set(other[::2])
    fake = {int(e): ({"Department": "Sales", "JobRole": "Zeta"} if e in zeta else {"Department": "Human Resources", "JobRole": "Alpha"})
            for e in t["EmployeeNumber"]}
    tools._position_cache = None
    return mock.patch.object(tools.d.graph, "entities", side_effect=lambda e: fake[int(e)])



class TestRecommendation(unittest.TestCase):
    def fake_positions(self, strong: bool):
        return fake_positions(self.t, self.cell, strong)

    def setUp(self):
        self.t = trained()
        self.cell = biggest_cell(self.t)
        self.b = self.t.cell_evidence(*self.cell)

    def items(self, reason=None, columns=None):
        c0, c1 = self.b["standing_out"][0][0], self.b["standing_out"][1][0]
        return [{"action": "Tinjau beban kerja tim", "evidence_columns": columns or [c0], "reason": reason or f"Nilai {c0} di sel ini {self.b['standing_out'][0][2]}."},
                {"action": "Perkuat dialog atasan", "evidence_columns": [c1], "reason": f"{c1} menonjol di sel ini."}]

    def record(self, items=None, summary=None, limits="Asosiasi dari skor model; bukan sebab.", cell=None):
        return self.t.record_recommendation(*(cell or self.cell), summary or f"Sel berisi {self.b['n']} karyawan, {self.b['exited']} keluar.", items or self.items(), limits)

    def test_accepted_and_marked(self):
        result = self.record()
        self.assertEqual(result, {"accepted": True, "cell": f"{self.cell[0]}|{self.cell[1]}", "recommendations": 2})
        saved = self.t.recommendations[self.cell]
        self.assertEqual(saved["review_status"], "not_reviewed")
        first = saved["recommendations"][0]
        source = A.DERIVED.get(first["evidence_columns"][0], (first["evidence_columns"][0],))[0]
        self.assertEqual(first["evidence_model_features"], first["evidence_columns"] if source in self.t.cluster_features else [])

    def test_long_text_rejected(self):
        items = self.items()
        items[1]["reason"] = "Dialog atasan menonjol di sel ini. " * 6
        problems = self.record(items)["problems"]
        self.assertEqual([p for p in problems if "characters" in p], [f"reason 2 has {len(items[1]['reason'])} characters, above "
                                                                      f"{rc.TEXT_LIMITS['reason']}; shorten it and do not repeat numbers given elsewhere"])
        self.assertNotIn(self.cell, self.t.recommendations)

    def test_html_entities_stored_as_text(self):
        items = self.items()
        items[0]["action"] = "Tinjau beban kerja tim R&amp;D"
        self.assertTrue(self.record(items, summary=f"Sel berisi {self.b['n']} karyawan &amp; {self.b['exited']} keluar.",
                                    limits="Asosiasi &amp; bukan sebab.")["accepted"])
        saved = self.t.recommendations[self.cell]
        self.assertEqual((saved["recommendations"][0]["action"], saved["summary"][-20:], saved["limits"]),
                         ("Tinjau beban kerja tim R&D", f"{self.b['n']} karyawan & {self.b['exited']} keluar."[-20:], "Asosiasi & bukan sebab."))

    def test_model_feature_marker_uses_cluster_features(self):
        self.t.train_evaluate("logistic_regression", features=["JobSatisfaction", "MonthlyIncome"])
        self.t.form_clusters("logistic_regression", A.APPROVED_THRESHOLD)
        self.b = self.t.cell_evidence(*self.cell)
        items = [{"action": "a", "evidence_columns": [c], "reason": "r"} for c, *_ in self.b["standing_out"][:3]]
        self.assertTrue(self.record(items)["accepted"])
        marks = {r["evidence_columns"][0]: r["evidence_model_features"] for r in self.t.recommendations[self.cell]["recommendations"]}
        self.assertEqual({c for c, m in marks.items() if m}, {c for c in marks if c in ("JobSatisfaction", "MonthlyIncome")})

    def test_order_and_size_rules(self):
        fresh = A.AnalyticsTools(data())
        fresh.train_evaluate("logistic_regression")
        fresh.form_clusters("logistic_regression", A.APPROVED_THRESHOLD)
        self.assertIn("call cell_evidence for this cell first", fresh.record_recommendation(*self.cell, "s", self.items(), "l")["problems"][0])
        self.assertIn("give 2 to 4", self.record(self.items()[:1])["problems"][0])
        self.assertIn("give 2 to 4", self.record(self.items() * 3)["problems"][0])
        self.assertIn("give 2 to 4", self.record("bukan daftar")["problems"][0])
        cells = pd.DataFrame({"p": self.t.d.table[A.PHASE], "c": self.t.clusters}).value_counts()
        small = next((p, c) for p in self.t.d.phases for c in A.CLUSTERS if cells.get((p, c), 0) < A.MIN_CELL)
        self.t.cell_evidence(*small)
        self.assertIn("below 15", self.record(cell=small)["problems"][0])
        self.assertEqual(len(self.t.rejected_recommendations), 4)                    # penolakan pertama tercatat di `fresh`
        self.assertEqual(len(fresh.rejected_recommendations), 1)

    def test_content_rules(self):
        problems = lambda **kw: " | ".join(self.record(**kw)["problems"])
        self.assertIn("forbidden column Gender", problems(limits="Gender tidak dipakai."))
        self.assertEqual(self.t.rejections[-1]["column"], "Gender")
        self.assertIn("forbidden column performance_achievement_index", problems(limits="Lihat performance_achievement_index."))
        self.assertNotIn("forbidden", problems(items=self.items(columns=["Hobby"])))                    # kunci evidence_columns bukan kata terlarang
        self.assertIn("column Hobby is not in this cell's evidence", problems(items=self.items(columns=["Hobby"])))
        self.assertIn("has no evidence_columns", problems(items=[{**self.items()[0], "evidence_columns": []}, self.items()[1]]))
        self.assertIn("number 99.9 is not in the evidence", problems(summary="Sebanyak 99.9 persen keluar."))
        self.assertIn("number 77,7 is not in the evidence", problems(items=self.items(reason="Sebanyak 77,7% rekan berisiko.")))
        self.assertIn("causal", problems(limits="Lembur menyebabkan keluar."))
        self.assertIn("claimed effect on risk", problems(items=self.items(reason="Langkah ini menurunkan risiko keluar.")))
        self.assertTrue(self.record(summary=f"Pada fase 1 dan {self.cell[0]} (0-5 tahun) ada {self.b['n']} karyawan.")["accepted"])
        for phase_text in ("fase 6-30", "fase 0–5", "Fase karier 31 - 40", "phase 6-30", "6–30 tahun"):              # uji L3 2026-12-02
            with self.subTest(phase_text=phase_text):
                r = self.record(summary=f"Di sel ini {phase_text} ada {self.b['n']} karyawan.")
                self.assertTrue(r["accepted"], r)
        self.assertIn("number 99 is not in the evidence", problems(summary=f"Di sel fase 6-30 ada 99 karyawan."))
        self.assertIn("number 30 is not in the evidence", problems(summary=f"Ada 30 karyawan di fase 2."))
        self.assertEqual(A.PHASE_MARKER.sub("|", "fase 2, fase 88, fase 6-30, 0-5 tahun"), "|, |8, |, |")            # nomor fase satu digit
        rate = str(round(self.b["exit_rate"] * 100, 1)).replace(".", ",")
        self.assertTrue(self.record(summary=f"Tingkat keluar {rate}% dari {self.b['n']} karyawan.")["accepted"])

    def test_job_role_and_department_must_match(self):
        problems = lambda text: " | ".join(self.record(summary=f"Sel berisi {self.b['n']} karyawan. {text}").get("problems", []))
        self.assertIn("'Sales Executive di Research & Development': no employee has job role Sales Executive",
                      problems("Evaluasi fungsi Sales Executive di Research & Development."))
        self.assertIn("'Laboratory Technician di Sales'", problems("Tinjau Laboratory Technician pada divisi Sales."))
        self.assertIn("'Human Resources di Sales'", problems("Dukung human resources dalam departemen sales."))
        for fine in ("Dukung Laboratory Technician di Research & Development.", "Peran Sales Executive di divisi Sales.",
                     "Peran Sales Executive dan karyawan di Research & Development.", "Research & Development memuat Sales Executive.",
                     "Laboratory Technician di Salesforce tidak dibahas.", "xLaboratory Technician di Sales tidak dibahas."):
            with self.subTest(fine=fine):
                self.assertTrue(self.record(summary=f"Sel berisi {self.b['n']} karyawan. {fine}")["accepted"])

    def test_graph_keys_need_graph_evidence(self):
        with self.fake_positions(strong=False):
            items = self.items(reason="Banyak karyawan sel di posisi ini.", columns=["most_linked_position"])
            self.assertIn("most_linked_position is not in this cell's evidence", " ".join(self.record(items)["problems"]))
            g = self.t.graph_cell_evidence(*self.cell)
        with self.fake_positions(strong=True):
            g = self.t.graph_cell_evidence(*self.cell)
            top = g["overrepresented_positions"][0]
            reason = (f"{top['employees']} karyawan di posisi {top['position']}, {str(top['times_company_share']).replace('.', ',')} kali porsinya; "
                      f"{str(top['position_high_risk_percent']).replace('.', ',')}% berisiko tinggi vs {str(g['company_high_risk_percent']).replace('.', ',')}%.")
            self.assertTrue(self.record(self.items(reason=reason, columns=["overrepresented_positions"]))["accepted"])
            for old in ("most_linked_position", "percent_job_role_peers_high_risk"):
                self.assertIn(f"{old} is not in this cell's evidence", " ".join(self.record(self.items(reason=reason, columns=[old]))["problems"]))

    def test_large_cell_is_not_called_small(self):
        n = self.b["n"]
        self.assertGreaterEqual(n, A.LARGE_CELL)
        for limits in ("Asosiasi; kelompok kecil sehingga tafsir hati-hati.", "Asosiasi; jumlah karyawan terbatas.", "Asosiasi; ukuran sel sangat sedikit."):
            with self.subTest(limits=limits):
                self.assertIn(f"the cell has {n} employees", " ".join(self.record(limits=limits).get("problems", [])))
        self.assertTrue(self.record(limits="Asosiasi; bukan sebab; ambang ditetapkan manusia.")["accepted"])
        with mock.patch.object(A, "LARGE_CELL", n + 1):
            self.assertTrue(self.record(limits="Asosiasi; kelompok kecil sehingga tafsir hati-hati.")["accepted"])

    def test_strong_graph_signal_must_be_used(self):
        with self.fake_positions(strong=True):
            problems = " ".join(self.record().get("problems", []))                 # bukti graf dihitung kode walau agen belum memintanya
            self.assertIn("Sales|Zeta at least 2.0 times its company share", problems)
            self.assertIn("must use overrepresented_positions", problems)
        self.t.evidence[self.cell].pop("graph", None)
        with self.fake_positions(strong=False):
            self.assertNotIn("must use overrepresented_positions", " ".join(self.record().get("problems", [])))


class TestScopeAndGate(unittest.TestCase):
    def test_hr_request(self):
        with self.assertRaisesRegex(ValueError, "cluster must be"):
            A.AnalyticsTools(data(), request={"cluster": "E"})
        with self.assertRaisesRegex(ValueError, "phase must be"):
            A.AnalyticsTools(data(), request={"cluster": "B", "phase": "phase_9"})
        phase = data().phases[0]
        t = trained(request={"cluster": "B", "phase": phase})
        self.assertIn("outside the request", t.cell_evidence(phase, "C")["error"])
        self.assertIn("outside the request", t.get_cluster("B")["error"])                    # tanpa fase = semua fase
        self.assertIn("outside the request", t.get_cluster("C", phase)["error"])
        self.assertIn("outside the request", t.record_recommendation(phase, "A", "s", [], "l")["problems"][0])
        self.assertNotIn("error", t.get_cluster("B", phase))
        self.assertEqual([r["tool"] for r in t.rejections], ["cell_evidence", "get_cluster", "get_cluster", "record_recommendation"])
        all_phases = trained(request={"cluster": "D"})
        self.assertNotIn("error", all_phases.get_cluster("D"))
        self.assertIn("outside the request", all_phases.get_cluster("A")["error"])

    def test_hc2_gate_and_finish(self):
        t = A.AnalyticsTools(data())
        self.assertEqual(t.request_hc2("tinjau"), {"error": rc.HC2_GATE})
        self.assertEqual(t.request_hc2("lagi"), {"error": rc.HC2_GATE})
        self.assertEqual(t.hc2_requests, ["tinjau", "lagi"])
        self.assertTrue(A.AnalyticsTools(data(hc2_approved=True)).request_hc2("x")["waiting_for_human"])
        self.assertEqual((t.finish("selesai"), t.summary), ({"finished": True}, "selesai"))

    def test_profile_and_status(self):
        t = A.AnalyticsTools(data(SPEC))
        p = t.data_profile()
        self.assertEqual((p["employees"], p["exited"]), (len(DF), int((DF[A.LABEL] == "Yes").sum())))
        self.assertIn("Attrition|FORBIDDEN: label (leakage)", p["columns"])
        self.assertIn("relative_pay|domain feature (HC1-044), computed inside each fold|allowed", p["columns"])
        self.assertIn("Knowledge Graph", p["data_source"])
        self.assertEqual(t.status(), {"models_trained": [], "clusters": False, "hr_request": None, "cell_evidence": [], "recommendations": [],
                                      "guardrail_rejections": 0})


class TestMemory(unittest.TestCase):
    def setUp(self):
        self.memory = Memory(Path(tempfile.mkdtemp()) / "m.jsonl")

    def write(self, kind, category, decision, **rule):
        return self.memory.write(agent="analytics", dataset="retention", category=category, rule={"kind": kind, **rule}, description="d",
                                 decision=decision, reason="r", author="human", check=A.evidence_check(self.memory))

    def test_check(self):
        cases = [("unknown", "analytics_model", "accepted", {}, "rule kind must be"), ("preferred_model", "analytics_evidence", "accepted", {"value": "random_forest"}, "belongs to category"),
                 ("preferred_model", "analytics_model", "rejected", {"value": "random_forest"}, "records a human decision 'accepted'"),
                 ("preferred_model", "analytics_model", "accepted", {"value": "random_forest", "extra": 1}, "only hold kind, value, column"),
                 ("preferred_model", "analytics_model", "accepted", {"value": "svm"}, "must be one of"),
                 ("evidence_column_excluded", "analytics_evidence", "rejected", {"column": "Age"}, "hard guardrail"),
                 ("evidence_column_excluded", "analytics_evidence", "rejected", {"column": "PercentSalaryHike"}, "still in use"),
                 ("evidence_column_excluded", "analytics_evidence", "rejected", {"column": "JobRole"}, "still in use"),
                 ("d_minimum", "analytics_recommendation", "accepted", {"value": 0.9}, "number from 0.2 to 0.8"),
                 ("d_minimum", "analytics_recommendation", "accepted", {"value": True}, "number from"),
                 ("exited_minimum_cell", "analytics_recommendation", "accepted", {"value": 1}, "integer from 2 to 30"),
                 ("exited_minimum_cell", "analytics_recommendation", "accepted", {"value": 5.0}, "integer from"),
                 ("exited_minimum_cell", "analytics_recommendation", "accepted", {"value": 5, "column": "threshold"}, "hard guardrail"),
                 ("forbidden_phrase", "analytics_recommendation", "rejected", {"value": "program"}, "specific")]
        for kind, category, decision, rule, expected in cases:
            result = self.write(kind, category, decision, **rule)
            self.assertFalse(result["accepted"], expected)
            self.assertIn(expected, result["reason"])
        self.assertEqual(self.memory.entries(), [])
        self.assertTrue(self.write("forbidden_phrase", "analytics_recommendation", "rejected", value="kenaikan gaji Gender merata")["accepted"])   # frasa boleh menyebut apa saja
        self.assertTrue(self.write("d_minimum", "analytics_recommendation", "accepted", value=0.8)["accepted"])
        self.assertTrue(self.write("exited_minimum_cell", "analytics_recommendation", "accepted", value=30)["accepted"])

    def test_evidence_exclusion_limit(self):
        usable = [c for c in A.EVIDENCE_COLUMNS if c not in A.ARTEFACT_COLUMNS]
        for c in usable[:len(usable) - A.MIN_EVIDENCE_LEFT]:
            self.assertTrue(self.write("evidence_column_excluded", "analytics_evidence", "rejected", column=c)["accepted"], c)
        self.assertIn("too broad", self.write("evidence_column_excluded", "analytics_evidence", "rejected", column=usable[-1])["reason"])

    def test_rules_are_applied_and_logged(self):
        self.write("preferred_model", "analytics_model", "accepted", value="gradient_boosting")
        t = A.AnalyticsTools(data(), memory=self.memory)
        t.train_evaluate("logistic_regression")
        result = t.form_clusters("logistic_regression", A.APPROVED_THRESHOLD)
        self.assertIn("MEMORY M-001: a human set model gradient_boosting", result["problems"][0])
        self.assertEqual(t.memory_log[0], {"tool": "form_clusters", "memory_entry": "M-001", "effect": "rejected model logistic_regression"})
        self.memory.revoke("M-001", "x", "human")
        t = trained(memory=self.memory)
        cell = biggest_cell(t)
        b = t.cell_evidence(*cell)
        excluded = b["standing_out"][0][0]
        self.write("evidence_column_excluded", "analytics_evidence", "rejected", column=excluded)
        b2 = t.cell_evidence(*cell)
        self.assertNotIn(excluded, [c for c, *_ in b2["standing_out"] + b2["phase_factors"]])
        self.assertEqual(b2["memory"], ["M-002"])
        weak = min(b2["standing_out"], key=lambda x: abs(x[1]))
        self.write("d_minimum", "analytics_recommendation", "accepted", value=0.8)
        self.write("exited_minimum_cell", "analytics_recommendation", "accepted", value=30)
        self.write("forbidden_phrase", "analytics_recommendation", "rejected", value="program pendampingan peran baru")
        items = [{"action": "Program pendampingan peran baru", "evidence_columns": [weak[0]], "reason": "r"},
                 {"action": "b", "evidence_columns": [b2["standing_out"][0][0]], "reason": "r"}]
        problems = " | ".join(t.record_recommendation(*cell, "s", items, "l")["problems"])
        self.assertIn("MEMORY M-003: recommendation 1 rests on thin evidence", problems)
        self.assertEqual("MEMORY M-004" in problems, b2["exited"] < 30)
        self.assertIn("MEMORY M-005: uses a phrase a human rejected", problems)
        self.assertEqual(t.status()["memory_applied"], len(t.memory_log))
        self.assertEqual(t.record_observation("sel D besar"), {"recorded": True, "id": "M-006"})
        self.assertEqual(t.observations, ["M-006"])
        row = self.memory.entries()[-1]
        self.assertEqual((row["agent"], row["dataset"], row["status"]), ("analytics", "retention", "unverified"))


def calls(*pairs):
    return Response(tool_calls=[{"name": name, "args": args} for name, args in pairs])


class TestToolsAndLoop(unittest.TestCase):
    def test_tool_list_and_prompt(self):
        t = A.AnalyticsTools(data())
        names = [x.name for x in A.analytics_tools(t)]
        self.assertEqual(names, ["data_profile", "train_evaluate", "rank_quality", "form_clusters", "get_cluster", "cell_evidence", "graph_cell_evidence",
                                 "record_recommendation", "status", "request_hc2", "finish"])
        memory = Memory(Path(tempfile.mkdtemp()) / "m.jsonl")
        with_memory = A.AnalyticsTools(data(), memory=memory)
        self.assertIn("record_observation", [x.name for x in A.analytics_tools(with_memory)])
        self.assertEqual(A.system_prompt(with_memory), A.SYSTEM)
        memory.write(agent="analytics", dataset="retention", category="analytics_model", rule={"kind": "preferred_model", "value": "random_forest"},
                     description="d", decision="accepted", reason="r", author="human", check=A.memory_check())
        self.assertTrue(A.system_prompt(with_memory).startswith(A.SYSTEM + A.MEMORY_HEADER))
        self.assertIn("in Indonesian", A.SYSTEM)
        self.assertIn(str(A.APPROVED_THRESHOLD), A.analytics_tools(t)[3].parameters["properties"]["risk_threshold"]["description"])
        self.assertIn("Cluster B in phase_1_0-5", A.hr_request_goal("B", "phase_1_0-5"))
        self.assertIn("(all phases)", A.hr_request_goal("D"))

    def test_run_agent(self):
        cell = biggest_cell(trained())
        script = [calls(("data_profile", {}), ("train_evaluate", {"model": "logistic_regression", "features": ["Age", "JobLevel"]})),
                  calls(("train_evaluate", {"model": "logistic_regression"})),
                  calls(("form_clusters", {"model": "logistic_regression", "risk_threshold": A.APPROVED_THRESHOLD}), ("cell_evidence", {"phase": cell[0], "cluster": cell[1]})),
                  calls(("request_hc2", {"summary": "tinjau", "reason": "x"})),
                  calls(("finish", {"summary": "Satu sel dianalisis; Age ditolak pagar; HC2 tertutup."}))]
        out = Path(tempfile.mkdtemp())
        client = FakeProvider(script)
        t, meta = A.run_agent("t", data(), client, out, pause=0)
        self.assertEqual((meta["status"], meta["steps"]), ("finished", 5))
        self.assertEqual((t.rejections[0]["column"], t.hc2_requests, list(t.evidence)), ("Age", ["tinjau"], [cell]))
        trace = [json.loads(line) for line in (out / "trace_agent_t.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertIn("ignored_args", trace[5]["result"])
        self.assertEqual(client.systems[0], A.SYSTEM)
        self.assertIn(A.GOAL, client.prompts[0])
        client = FakeProvider([calls(("finish", {"summary": "s"}))])
        t, meta = A.run_agent("h", data(), client, out, goal=A.hr_request_goal("B"), request={"cluster": "B"}, pause=0)
        self.assertEqual((meta["status"], t.request), ("finished", {"cluster": "B"}))
        self.assertIn("HR asks for Cluster B", client.prompts[0])


@unittest.skipUnless(os.environ.get("AGENTIC_DS_RISET_WORKFLOW"), "set AGENTIC_DS_RISET_WORKFLOW ke riset/Workflow untuk uji data nyata")
class TestRound1Data(unittest.TestCase):
    """`retention_v3` putaran pertama lewat graf acuan: tabel sama dengan data terkunci, bukti graf sama dengan prototipe notebook."""

    def test_graph_evidence_matches_prototype(self):
        from tests.test_stage5 import round1_retention
        d = round1_retention(Path(os.environ["AGENTIC_DS_RISET_WORKFLOW"]))
        nodes, rels = reference_graph(R5.graph_table(d))
        t = A.AnalyticsTools(A.prepare_data(nodes, rels, d.set_index(A.ID)[A.LABEL], list(d.columns)))
        allowed = [c for c in d.columns if c not in A.FORBIDDEN or c == A.ID]
        pd.testing.assert_frame_equal(t.d.table[allowed], d.sort_values(A.ID).reset_index(drop=True)[allowed], check_dtype=False)
        t.train_evaluate("logistic_regression", threshold="from_training")
        t.form_clusters("logistic_regression", A.APPROVED_THRESHOLD)
        t.cell_evidence("phase_1_0-5", "B")
        g = t.graph_cell_evidence("phase_1_0-5", "B")
        top = g["overrepresented_positions"][0]
        self.assertEqual(top, {"position": "Sales|Sales Representative", "employees": 32, "percent_of_cell": 34.4, "percent_of_company": 5.6,
                               "times_company_share": 6.1, "position_high_risk_percent": 50.6})
        self.assertEqual((g["company_high_risk_percent"], t.evidence[("phase_1_0-5", "B")]["graph_strong"]), (17.9, "Sales|Sales Representative"))


if __name__ == "__main__":
    unittest.main()
