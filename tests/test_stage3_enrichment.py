"""Uji tahap 3: aturan, bahasa rumus, dan agen fitur domain (klien palsu, data sintetis). Agen program retensi diuji di
`test_stage6_retention_programs.py` (S7)."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from agentic_ds.common.llm import Response
from tests.fake_llm import FakeProvider
from agentic_ds.stages.stage3_enrichment import enrichment as r

BASE = dict(Attrition="No", Age=30, Gender="Male", MaritalStatus="Single", Department="Sales", TotalWorkingYears=10, JobRole="Sales Executive",
            JobLevel=2, PerformanceRating=3, JobInvolvement=3, WorkLifeBalance=3, OverTime="No", BusinessTravel="Travel_Rarely",
            MonthlyIncome=6000, PercentSalaryHike=15, StockOptionLevel=1, YearsSinceLastPromotion=1, TrainingTimesLastYear=3,
            DistanceFromHome=2, YearsWithCurrManager=2, RelationshipSatisfaction=3, EnvironmentSatisfaction=3, JobSatisfaction=3,
            YearsAtCompany=5, NumCompaniesWorked=2)
EMPLOYEES = {
    1: dict(OverTime="Yes", BusinessTravel="Travel_Frequently", StockOptionLevel=0),     # workload_review + transparent_compensation
    2: dict(PerformanceRating=4),                                                        # hanya achievement_recognition
    3: dict(PerformanceRating=4, EnvironmentSatisfaction=1),                             # culture_strengthening (+ achievement_recognition)
}


def frame(extra_rows=0):
    rows = [{**BASE, "EmployeeNumber": n, **d} for n, d in EMPLOYEES.items()]
    rng = np.random.default_rng(0)
    for i in range(extra_rows):
        years_at = int(rng.integers(0, 15))
        rows.append({**BASE, "EmployeeNumber": 100 + i, "TotalWorkingYears": years_at + int(rng.integers(0, 25)), "YearsAtCompany": years_at,
                     "YearsSinceLastPromotion": int(rng.integers(0, years_at + 1)), "NumCompaniesWorked": int(rng.integers(0, 9)),
                     "Department": ["Sales", "Research & Development", "Human Resources"][i % 3], "MonthlyIncome": int(rng.integers(2000, 15000)),
                     "JobLevel": 1 + i % 3, "JobSatisfaction": int(rng.integers(1, 5)), "EnvironmentSatisfaction": int(rng.integers(1, 5)),
                     "WorkLifeBalance": int(rng.integers(1, 5)), "OverTime": ["Yes", "No"][i % 2]})
    return pd.DataFrame(rows)


class TestRules(unittest.TestCase):
    def test_columns_and_values(self):
        d = r.enrich_rules(pd.DataFrame([{**BASE, "EmployeeNumber": i, "TotalWorkingYears": y} for i, y in enumerate([0, 5, 6, 30, 31, 40])]))
        self.assertEqual(list(d["career_phase"]), ["phase_1_0-5", "phase_1_0-5", "phase_2_6-30", "phase_2_6-30", "phase_3_31-40", "phase_3_31-40"])
        self.assertFalse(set(r.UNSOURCED_COLUMNS) & set(d.columns))           # patokan departemen tanpa sumber tidak dibuat lagi
        for c in r.RULE_COLUMNS:
            self.assertIn(c, d.columns)

    def test_input_not_modified(self):
        f = frame()
        before = f.copy()
        r.enrich_rules(f)
        pd.testing.assert_frame_equal(f, before)

    def test_indices(self):
        cases = [(dict(PerformanceRating=4, JobInvolvement=3), "high"), (dict(PerformanceRating=4, JobInvolvement=2), "medium"),
                 (dict(PerformanceRating=3, JobInvolvement=2), "low"), (dict(PerformanceRating=3, JobInvolvement=3), "medium")]
        for d, expected in cases:
            self.assertEqual(r.performance_index({**BASE, **d}), expected, d)
        cases = [(dict(), "high"), (dict(OverTime="Yes"), "medium"), (dict(WorkLifeBalance=2, OverTime="Yes"), "low"),
                 (dict(WorkLifeBalance=2, BusinessTravel="Travel_Frequently"), "low"), (dict(WorkLifeBalance=2), "medium"),
                 (dict(BusinessTravel="Travel_Frequently"), "medium")]
        for d, expected in cases:
            self.assertEqual(r.flexibility_index({**BASE, **d}), expected, d)

    def test_development_indicators(self):
        rows = [dict(Department="Sales", JobRole="Manager", TrainingTimesLastYear=t, JobLevel=lv, TotalWorkingYears=y)
                for t, lv, y in ((2, 3, 10), (2, 4, 20), (6, 5, 0))]
        rows += [dict(Department="Human Resources", JobRole="Manager", TrainingTimesLastYear=t, JobLevel=1, TotalWorkingYears=1) for t in (0, 1)]
        d = r.development_indicators(pd.DataFrame([{**BASE, "EmployeeNumber": i, **x} for i, x in enumerate(rows)]))
        self.assertEqual(list(d["training_gap"]), [0.0, 0.0, -4.0, 0.5, -0.5])        # median (bukan rata-rata) per pasangan: Manager Sales 2, Manager HR 0,5
        self.assertEqual(list(d["career_velocity"]), [0.2, 0.15, 4.0, 0.0, 0.0])      # TotalWorkingYears 0 dihitung 1
        self.assertEqual(list(d.columns[-2:]), r.DEVELOPMENT_INDICATORS)
        f = frame()
        before = f.copy()
        out = r.enrich(f)
        pd.testing.assert_frame_equal(f, before)
        pd.testing.assert_frame_equal(out.drop(columns=r.DEVELOPMENT_INDICATORS), r.enrich_rules(f))
        self.assertTrue(set(r.DEVELOPMENT_INDICATORS) <= r.FEATURE_FORBIDDEN)                 # agen fitur tidak memakainya
        self.assertFalse(set(r.DEVELOPMENT_INDICATORS) & set(r.build_vocabulary(out).columns))


def call(tool, **args):
    return {"name": tool, "args": args}


class TestRetentionAgent(unittest.TestCase):
    """Enrichment Agent fase fitur domain: satu loop untuk seluruh data, hasil disimpan dan dilanjutkan."""

    def test_saved_and_resumed(self):
        df = r.enrich_rules(frame(extra_rows=40))
        with tempfile.TemporaryDirectory() as out:
            res = r.run_agent("run", df, FakeProvider([Response(text="diam", input_tokens=7)] * 2), out)   # loop berhenti setelah dua langkah tanpa alat
            saved = json.loads((Path(out) / "features_run.json").read_text(encoding="utf-8"))
            self.assertEqual((saved["spec"], saved["meta"]["tokens"], saved["meta"]["status"]), ([], 14, "stopped: no tool call"), saved["meta"])
            self.assertTrue((Path(out) / "trace_agent_run_features.jsonl").exists())
            unused = FakeProvider([])
            self.assertEqual(r.run_agent("run", df, unused, out), res)             # tersimpan: tidak ada panggilan baru
            self.assertEqual(unused.prompts, [])

    def test_feature_rejections_counted(self):
        client = FakeProvider([Response(tool_calls=[call("view_column_dictionary")]),
                               Response(tool_calls=[call("propose_feature", name="bad_one", formula="Gender == 'Male'", theory="teori panjang sekali",
                                                         reason="alasan cukup panjang ya")]), Response(text="diam"), Response(text="diam")])
        with tempfile.TemporaryDirectory() as out:
            res = r.run_agent("run", r.enrich_rules(frame(extra_rows=40)), client, out)
        self.assertEqual((res["rejected"], res["guardrail_rejections"]), (1, 1))


class TestFormula(unittest.TestCase):
    def setUp(self):
        self.df = r.enrich_rules(frame(extra_rows=40))
        self.vocab = r.build_vocabulary(self.df)

    def ev(self, formula, ref=None):
        return r.evaluate_formula(formula, self.df, self.vocab, ref)

    def test_vocabulary_excludes_forbidden(self):
        for c in ("Attrition", "Age", "Gender", "MaritalStatus", "EmployeeNumber", "career_phase", "performance_achievement_index"):
            self.assertNotIn(c, self.vocab.columns)
        self.assertIn("OverTime", self.vocab.categories)
        with self.assertRaises(ValueError):
            r.build_vocabulary(self.df.assign(Unknown=1))

    def test_allowed_forms(self):
        v, info = self.ev("YearsSinceLastPromotion / (YearsAtCompany + 1)")
        self.assertAlmostEqual(v.iloc[0], 1 / 6)
        self.assertEqual(info["columns"], ["YearsAtCompany", "YearsSinceLastPromotion"])
        v, _ = self.ev("mean(JobSatisfaction, EnvironmentSatisfaction, 1)")
        self.assertAlmostEqual(v.iloc[2], (3 + 1 + 1) / 3)
        v, _ = self.ev('if_else((OverTime == "Yes") & (WorkLifeBalance <= 3), 1, 0)')
        self.assertEqual(v.iloc[0], 1.0); self.assertEqual(v.iloc[1], 0.0)
        v, _ = self.ev('(OverTime != "Yes") | (JobLevel > 1)')
        self.assertEqual(v.dtype, float)
        v, info = self.ev("MonthlyIncome / group_median(MonthlyIncome, JobLevel)")
        self.assertTrue(info["group_median"])
        self.assertAlmostEqual(-self.ev("-MonthlyIncome")[0].iloc[0], 6000)

    def test_group_median_uses_reference(self):
        ref = self.df.assign(MonthlyIncome=self.df["MonthlyIncome"] * 2)
        own, _ = self.ev("group_median(MonthlyIncome, JobLevel)")
        from_ref, _ = self.ev("group_median(MonthlyIncome, JobLevel)", ref=ref)
        pd.testing.assert_series_equal(from_ref, own * 2, check_names=False)

    def test_rejected_forms(self):
        rejected = ["__import__('os').system('dir')", "open('x')", "MonthlyIncome ** 2", "MonthlyIncome % 3", "JobLevel < 2 < 3",
                    "OverTime + 1", 'OverTime > "Yes"', 'OverTime == "Maybe"', "JobLevel == Department", "mean(JobLevel)",
                    "group_median(MonthlyIncome)", "group_median(OverTime, JobLevel)", "group_median(MonthlyIncome, TotalWorkingYears)",
                    "max((JobLevel > 1), 1, 2)", "JobLevel" + " + JobLevel" * 30,
                    "if_else(JobLevel, 1, 0)", "OverTime == 'Yes' & JobLevel > 1", "[JobLevel]", "1 + 2", "True + JobLevel", "Unknown + 1",
                    "", "x" * 301, "JobLevel +", "mean(a=JobLevel, b=JobLevel)", "JobLevel.real", "JobLevel and JobLevel", "abs(JobLevel)"]
        for f in rejected:
            with self.assertRaises(r.FormulaError, msg=f) as c:
                self.ev(f)
            self.assertFalse(c.exception.guardrail, f)

    def test_forbidden_columns_are_guardrail(self):
        for f in ("Age / 2", "mean(JobLevel, Attrition)", "group_median(MonthlyIncome, Gender)", "career_phase == 'x'", "EmployeeNumber + 1"):
            with self.assertRaises(r.GuardrailError, msg=f):
                self.ev(f)

    def test_unsourced_columns_of_old_locked_data_are_guardrail(self):
        old = self.df.assign(industry_attrition_benchmark=0.2, market_demand_index="high")   # data terkunci lama masih memuatnya
        vocab = r.build_vocabulary(old)
        for f in ("industry_attrition_benchmark * 2", "market_demand_index == 'high'"):
            with self.assertRaises(r.GuardrailError, msg=f):
                r.evaluate_formula(f, old, vocab)


class TestFeatureCheck(unittest.TestCase):
    def setUp(self):
        self.df = r.enrich_rules(frame(extra_rows=40))
        self.vocab = r.build_vocabulary(self.df)

    def check(self, name="stagnation_ratio", formula="YearsSinceLastPromotion / (YearsAtCompany + 1) + JobLevel", others=None,
              theory="teori stagnasi (Penulis, 2000)", reason="stagnasi karier menandai risiko"):
        return r.check_feature(name, formula, theory, reason, self.df, self.vocab, others or {})

    def rules(self, result):
        return [rule for rule, _ in result[0]]

    def test_valid(self):
        problems, v, info, guardrail = self.check()
        self.assertEqual((problems, guardrail), ([], False))
        self.assertEqual(len(v), len(self.df))

    def test_rules(self):
        self.assertEqual(self.rules(self.check(name="Bad Name")), ["name"])
        self.assertEqual(self.rules(self.check(name="MonthlyIncome")), ["name"])
        self.assertEqual(self.rules(self.check(name="career_phase")), ["name"])
        self.assertEqual(self.rules(self.check(theory="pendek", reason="pendek")), ["text", "text"])
        self.assertEqual(self.rules(self.check(formula="Age + 1")), ["guardrail_column"])
        self.assertTrue(self.check(formula="Age + 1")[3])
        self.assertEqual(self.rules(self.check(formula="JobLevel ** 2")), ["formula"])
        self.assertEqual(self.rules(self.check(formula="MonthlyIncome / (YearsSinceLastPromotion - 1)")), ["non_finite"])
        self.assertEqual(self.rules(self.check(formula="JobLevel * 0")), ["constant"])
        self.assertEqual(self.rules(self.check(formula="MonthlyIncome * 2")), ["column_copy"])

    def test_duplicates(self):
        _, v, info, _ = self.check()
        same = self.check(name="other", others={"stagnation_ratio": (v, info)})
        self.assertEqual(self.rules(same), ["duplicate_feature"])
        scaled = self.check(name="other", formula="2 * (YearsSinceLastPromotion / (YearsAtCompany + 1) + JobLevel)", others={"stagnation_ratio": (v, info)})
        self.assertEqual(self.rules(scaled), ["duplicate_feature"])


class TestFeatureAgent(unittest.TestCase):
    def setUp(self):
        self.df = r.enrich_rules(frame(extra_rows=40))

    def test_tools(self):
        t = r.FeatureTools(self.df, r.build_vocabulary(self.df))
        self.assertIn("view_column_dictionary", t.propose_feature("a_b", "JobLevel + 1", "teori panjang sekali", "alasan cukup panjang ya")["problems"][0])
        d = t.view_column_dictionary()
        self.assertIn("Attrition", d["forbidden_columns"])
        self.assertNotIn("Attrition", [c["column"] for c in d["columns"]])
        self.assertIn("GUARDRAIL", t.view_column_summary("Attrition")["problems"][0])
        self.assertEqual(len(t.guardrail_rejections), 1)
        self.assertIn("frequency", t.view_column_summary("OverTime"))
        self.assertIn("mean", t.view_column_summary("JobLevel"))
        res = t.propose_feature("tenure_share", "YearsAtCompany / (TotalWorkingYears + 1) + JobLevel", "teori embeddedness (Mitchell, 2001)", "proporsi karier di perusahaan ini")
        self.assertEqual(res["status"], "accepted", res)
        self.assertEqual(t.spec()[0]["source_status"], "unverified")
        self.assertNotIn("_info", t.spec()[0])
        self.assertEqual(t.propose_feature("bad", "Gender == 'Male'", "teori panjang sekali", "alasan cukup panjang ya")["status"], "rejected")
        self.assertEqual(len(t.guardrail_rejections), 2)
        self.assertEqual(t.finish("x")["status"], "rejected")
        self.assertEqual(t.remove_proposal("tenure_share")["status"], "removed")
        self.assertEqual(t.remove_proposal("tenure_share")["status"], "rejected")

    def test_max_features(self):
        t = r.FeatureTools(self.df, r.build_vocabulary(self.df))
        t.view_column_dictionary()
        t.proposals = {f"f{i}": {} for i in range(r.MAX_FEATURES)}
        self.assertIn("limit", t.propose_feature("new_one", "JobLevel + MonthlyIncome", "teori panjang sekali", "alasan cukup panjang ya")["problems"][0])

    def test_agent_run(self):
        formulas = ["YearsAtCompany / (TotalWorkingYears + 1)", "YearsSinceLastPromotion / (YearsAtCompany + 1)", "mean(JobSatisfaction, EnvironmentSatisfaction, WorkLifeBalance)",
                    "MonthlyIncome / (group_median(MonthlyIncome, JobLevel) + 1)", "NumCompaniesWorked / (TotalWorkingYears + 1)"]
        props = [call("propose_feature", name=f"feature_{i}", formula=f, theory="teori turnover (Penulis, 2000)", reason="alasan yang cukup panjang") for i, f in enumerate(formulas)]
        script = [Response(tool_calls=[call("view_column_dictionary")]), Response(tool_calls=props[:3]), Response(tool_calls=[call("finish", summary="terlalu cepat")]),
                  Response(tool_calls=props[3:]), Response(tool_calls=[call("finish", summary="lima fitur")])]
        with tempfile.TemporaryDirectory() as out:
            client = FakeProvider(script)
            t, meta = r.run_feature_agent("f", self.df, client, out)
        self.assertEqual((meta["status"], meta["steps"], len(t.spec())), ("finished", 5, 5))
        self.assertIn("at least 5", client.prompts[3])
        self.assertEqual(client.prompts[1].count('"Attrition"'), 1)                     # hanya di daftar kolom terlarang

    def test_approved_spec_and_compute(self):
        spec = [{"name": "a_ratio", "formula": "YearsAtCompany / (TotalWorkingYears + 1)"}, {"name": "b_pay", "formula": "MonthlyIncome / group_median(MonthlyIncome, JobLevel)"}]
        approved = r.approved_spec(spec, {"b_pay": "HC1-001 approve"})
        self.assertEqual([(p["name"], p["hc1_decision"]) for p in approved], [("b_pay", "HC1-001 approve")])
        with self.assertRaises(ValueError):
            r.approved_spec(spec, {"missing": "x"})
        vocab = r.build_vocabulary(self.df)
        train, test = self.df.iloc[:20], self.df.iloc[20:]
        out = r.compute_features(spec, test, vocab, ref=train)
        self.assertEqual(list(out.columns), ["a_ratio", "b_pay"])
        expected = test["MonthlyIncome"] / test["JobLevel"].map(train.groupby("JobLevel")["MonthlyIncome"].median())
        np.testing.assert_allclose(out["b_pay"], expected)


if __name__ == "__main__":
    unittest.main()
