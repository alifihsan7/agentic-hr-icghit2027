"""Uji tahap 4: pemeriksa spesifikasi fitur, alat Validation Agent, memori, dan loop (klien palsu, data sintetis)."""
import json
import os
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from agentic_ds.common.llm import Budget, Response
from tests.fake_llm import FakeProvider
from agentic_ds.common.memory import Memory
from agentic_ds.stages.stage3_enrichment import enrichment as e
from agentic_ds.stages.stage4_validation import validation as v
from tests.test_stage3_enrichment import BASE, EMPLOYEES

DEPARTMENTS = ["Sales", "Research & Development", "Human Resources"]
SPEC = [
    {"name": "promotion_stagnation", "formula": "YearsSinceLastPromotion / (YearsAtCompany + 1)", "theory": "Stagnasi karier (sumber tidak pasti)",
     "reason": "Lama tanpa promosi dibanding masa kerja.", "columns_used": ["YearsAtCompany", "YearsSinceLastPromotion"], "uses_group_median": False,
     "source_status": "unverified"},
    {"name": "relative_pay", "formula": "MonthlyIncome / (group_median(MonthlyIncome, JobLevel) + 1)", "theory": "Teori keadilan (Adams, 1965)",
     "reason": "Gaji dibanding median level yang sama.", "columns_used": ["JobLevel", "MonthlyIncome"], "uses_group_median": True,
     "source_status": "verified"},
]


def setUpModule():
    warnings.simplefilter("ignore", RuntimeWarning)          # korelasi dengan kolom konstan pada data sintetis


def preprocessed(n=57):
    """Tiga karyawan sampel (1, 2, 3) dan `n` karyawan lain; tanpa pelanggaran aturan apa pun."""
    rows = [{**BASE, "EmployeeNumber": k, "MonthlyIncome": 14000, **d} for k, d in EMPLOYEES.items()]
    for i in range(n):
        years = i % 12
        rows.append({**BASE, "EmployeeNumber": 100 + i, "Attrition": "Yes" if i % 4 == 0 else "No", "Department": DEPARTMENTS[i % 3],
                     "TotalWorkingYears": years + i % 7, "YearsAtCompany": years, "YearsSinceLastPromotion": min(years, i % 5),
                     "NumCompaniesWorked": i % 6, "MonthlyIncome": (3000 + 150 * i) * (1 + i % 3), "JobLevel": 1 + i % 3, "JobSatisfaction": 1 + i % 4,
                     "EnvironmentSatisfaction": 1 + (i // 2) % 4, "WorkLifeBalance": 1 + (i // 3) % 4, "OverTime": ["Yes", "No"][i % 2],
                     "PercentSalaryHike": 11 + i % 10, "DistanceFromHome": 1 + i % 20})
    d = pd.DataFrame(rows)
    d["YearsInCurrentRole"] = d["YearsAtCompany"].clip(upper=1)
    d["YearsWithCurrManager"] = d["YearsAtCompany"].clip(upper=2)
    d["Education"], d["EducationField"] = 3, "Medical"
    return d


def enriched(pre=None):
    """Data hasil Enrichment: kolom aturan. Program retensi tidak lagi di tahap 3 (S7)."""
    return e.enrich_rules(preprocessed() if pre is None else pre)


def at(df, number):
    return df.index[df[e.ID] == number][0]


class TestFeatureSpec(unittest.TestCase):
    def setUp(self):
        self.df = enriched()

    def errors(self, spec, **kw):
        return {name: sorted({rule for level, rule, _ in rows if level == "error"}) for name, rows in v.check_feature_spec(spec, self.df, **kw).items()}

    def feature(self, formula, columns, group_median=False, name="broken_feature"):
        return {**SPEC[0], "name": name, "formula": formula, "columns_used": columns, "uses_group_median": group_median}

    def test_clean_spec_has_only_source_note(self):
        report = v.check_feature_spec(SPEC, self.df)
        self.assertEqual(list(report), ["promotion_stagnation", "relative_pay"])
        self.assertEqual([(level, rule) for level, rule, _ in report["promotion_stagnation"]], [("note", "source")])
        self.assertEqual(report["relative_pay"], [])                    # sumbernya sudah berstatus verified

    def test_guardrail_and_formula_errors(self):
        self.assertEqual(self.errors([self.feature('if_else(Attrition == "Yes", 1, 0)', [])]), {"broken_feature": ["guardrail_column"]})
        self.assertEqual(self.errors([self.feature("Age / (TotalWorkingYears + 1)", [])]), {"broken_feature": ["guardrail_column"]})
        self.assertEqual(self.errors([self.feature("__import__('os').getcwd()", [])]), {"broken_feature": ["formula"]})

    def test_specification_must_match_parsed_formula(self):
        self.assertEqual(self.errors([{**SPEC[0], "columns_used": ["JobLevel"]}]), {"promotion_stagnation": ["specification"]})
        self.assertEqual(self.errors([{**SPEC[1], "uses_group_median": False}]), {"relative_pay": ["specification"]})
        self.assertEqual(self.errors([{**SPEC[0], "uses_group_median": True}]), {"promotion_stagnation": ["specification"]})

    def test_enrichment_checker_is_rerun(self):
        cases = {"non_finite": self.feature("YearsSinceLastPromotion / YearsAtCompany", ["YearsAtCompany", "YearsSinceLastPromotion"]),
                 "constant": self.feature("JobLevel - JobLevel + 1", ["JobLevel"]), "column_copy": self.feature("MonthlyIncome * 3", ["MonthlyIncome"]),
                 "text": {**SPEC[0], "theory": "x"}, "name": {**SPEC[0], "name": "Bad Name"}}
        for rule, feature in cases.items():
            self.assertIn(rule, self.errors([feature])[feature["name"]], rule)

    def test_non_finite_also_fails_folds_but_not_label(self):
        found = self.errors([self.feature("YearsSinceLastPromotion / YearsAtCompany", ["YearsAtCompany", "YearsSinceLastPromotion"])])["broken_feature"]
        self.assertEqual(found, ["fold", "non_finite"])

    def test_duplicates(self):
        copy = {**SPEC[0], "name": "stagnation_again", "formula": SPEC[0]["formula"] + " * 1"}
        self.assertEqual(self.errors([SPEC[0], copy]), {"promotion_stagnation": [], "stagnation_again": ["duplicate_feature"]})
        self.assertEqual(self.errors([SPEC[0], dict(SPEC[0])]), {"promotion_stagnation": ["name"]})

    def test_broken_feature_does_not_affect_the_next(self):
        self.assertEqual(self.errors([self.feature('if_else(Attrition == "Yes", 1, 0)', []), SPEC[0]]),
                         {"broken_feature": ["guardrail_column"], "promotion_stagnation": []})

    def test_group_missing_from_training_fold(self):
        feature = self.feature("MonthlyIncome / group_median(MonthlyIncome, JobLevel)", ["JobLevel", "MonthlyIncome"], group_median=True)
        self.assertEqual(self.errors([feature]), {"broken_feature": []})
        level3 = np.where(self.df["JobLevel"] == 3)[0]
        folds = [(np.setdiff1d(np.arange(len(self.df)), level3), level3)]
        report = v.check_feature_spec([feature], self.df, folds=folds)["broken_feature"]
        self.assertEqual([(level, rule, message) for level, rule, message in report if level == "error"],
                         [("error", "fold", "not finite in 1 of 1 folds when group_median comes from the training fold only")])

    def test_label_dependence_is_caught_when_the_guardrail_leaks(self):
        vocab = e.build_vocabulary(self.df)
        leaky = e.FeatureVocabulary(columns=[*vocab.columns, "Attrition"], numeric=vocab.numeric, categories={**vocab.categories, "Attrition": ["No", "Yes"]},
                                    forbidden=vocab.forbidden - {"Attrition"})
        feature = self.feature('if_else(Attrition == "Yes", 1, 0) + JobLevel', ["Attrition", "JobLevel"])
        self.assertEqual(self.errors([feature], vocab=leaky), {"broken_feature": ["label"]})
        self.assertEqual(self.errors([SPEC[0]], vocab=leaky), {"promotion_stagnation": []})
        self.assertEqual(self.errors([SPEC[0]]), self.errors([SPEC[0]], vocab=vocab))
        without_label = self.df.drop(columns=["Attrition"])
        self.assertEqual(v.check_feature_spec([SPEC[1]], without_label)["relative_pay"], [])

    def test_similarity_notes_are_not_errors(self):
        a = self.feature("MonthlyIncome + 2000 * JobSatisfaction", ["JobSatisfaction", "MonthlyIncome"], name="pay_and_satisfaction")
        b = self.feature("MonthlyIncome + 2000 * JobSatisfaction + 3000 * WorkLifeBalance", ["JobSatisfaction", "MonthlyIncome", "WorkLifeBalance"],
                         name="pay_satisfaction_balance")
        report = v.check_feature_spec([a, b], self.df)
        self.assertEqual([r for rows in report.values() for r in rows if r[0] == "error"], [])
        notes = {name: {rule: message for _, rule, message in rows} for name, rows in report.items()}
        self.assertIn("MonthlyIncome (|r| = 0.9", notes["pay_and_satisfaction"]["similar_column"])
        self.assertIn("similar to feature pay_satisfaction_balance", notes["pay_and_satisfaction"]["similar_feature"])
        self.assertIn("similar to feature pay_and_satisfaction", notes["pay_satisfaction_balance"]["similar_feature"])
        self.assertNotIn("similar_feature", {rule for _, rule, _ in v.check_feature_spec(SPEC, self.df)["promotion_stagnation"]})
        negative = self.feature("0 - MonthlyIncome - 2000 * JobSatisfaction", ["JobSatisfaction", "MonthlyIncome"], name="negative_pay")
        notes = {rule: message for _, rule, message in v.check_feature_spec([negative], self.df)["negative_pay"]}
        self.assertIn("MonthlyIncome (|r| = 0.9", notes["similar_column"])          # korelasi negatif juga mirip

    def test_default_folds(self):
        folds = v.default_folds(60)
        self.assertEqual(len(folds), 15)
        for repeat in range(3):
            tests = [set(test) for _, test in folds[repeat * 5:repeat * 5 + 5]]
            self.assertEqual(set().union(*tests), set(range(60)))
            self.assertEqual(sum(len(t) for t in tests), 60)
        for train, test in folds:
            self.assertFalse(set(train) & set(test))
            self.assertEqual(len(train) + len(test), 60)
        self.assertNotEqual(set(folds[0][1]), set(folds[5][1]))
        again = v.default_folds(60)
        self.assertTrue(all((a[1] == b[1]).all() for a, b in zip(folds, again)))
        self.assertEqual(len(v.default_folds(60, splits=4, repeats=2)), 8)


class TestTools(unittest.TestCase):
    def setUp(self):
        self.pre = preprocessed()
        self.df = enriched(self.pre)

    def tools(self, df=None, **kw):
        return v.ValidationTools(self.df if df is None else df, self.pre, **kw)

    def flagged(self, t, result):
        return t.refs[result["ref"]]

    def test_clean_data_has_no_issue(self):
        t = self.tools(feature_spec=SPEC)
        self.assertEqual(t.check_original_integrity(), {"columns_changed": {}, "note": "all original columns equal the reference"})
        for check in (t.check_career_phase, t.check_tenure_logic, t.check_duplicate_ids):
            self.assertEqual(check(), {"rows": 0}, check.__name__)
        self.assertEqual({k: r["rows"] for k, r in t.check_retention_indices()["by_index"].items()},
                         {"performance_achievement_index": 0, "work_flexibility_index": 0})
        self.assertEqual(t.check_proposed_features()["errors_by_feature"], {})
        self.assertEqual(t.refs, {})

    def test_profile(self):
        p = self.tools().data_profile()
        self.assertEqual((p["rows"], p["duplicate_ids"], p["has_reference"], p["has_feature_spec"]), (60, 0, True, False))
        self.assertEqual(p["empty_by_column"], {})
        self.assertIn("MonthlyIncome", p["numeric_columns"])
        self.assertIn("career_phase", p["text_columns"])
        p = v.ValidationTools(self.df, feature_spec=SPEC).data_profile()
        self.assertEqual((p["has_reference"], p["has_feature_spec"]), (False, True))

    def test_original_integrity(self):
        d = self.df.copy()
        d.loc[at(d, 105), "MonthlyIncome"] += 1000
        t = self.tools(d)
        changed = t.check_original_integrity()["columns_changed"]
        self.assertEqual(list(changed), ["MonthlyIncome"])
        self.assertEqual((changed["MonthlyIncome"]["rows"], self.flagged(t, changed["MonthlyIncome"])), (1, [105]))
        self.assertEqual(self.tools(d, original_columns=["Department"]).check_original_integrity()["columns_changed"], {})
        self.assertIn("no trusted reference", v.ValidationTools(d).check_original_integrity()["error"])
        self.assertIn("row count", self.tools(d.iloc[:-1]).check_original_integrity()["error"])
        self.assertIn("MonthlyIncome", self.tools(d.drop(columns=["MonthlyIncome"])).check_original_integrity()["error"])

    def test_original_integrity_treats_two_empty_cells_as_equal(self):
        pre = self.pre.astype({"DistanceFromHome": float})
        pre.loc[at(pre, 105), "DistanceFromHome"] = np.nan
        d = self.df.astype({"DistanceFromHome": float})
        d.loc[at(d, 105), "DistanceFromHome"] = np.nan
        self.assertEqual(v.ValidationTools(d, pre).check_original_integrity()["columns_changed"], {})
        d.loc[at(d, 106), "DistanceFromHome"] = np.nan
        t = v.ValidationTools(d, pre)
        self.assertEqual(self.flagged(t, t.check_original_integrity()["columns_changed"]["DistanceFromHome"]), [106])

    def test_career_phase(self):
        d = self.df.copy()
        d.loc[at(d, 101), "career_phase"] = "phase_3_31-40"
        t = self.tools(d)
        self.assertEqual(self.flagged(t, t.check_career_phase()), [101])
        self.assertIn("career_phase", self.tools(d.drop(columns=["career_phase"])).check_career_phase()["error"])
        boundary = e.enrich_rules(pd.DataFrame([{**BASE, "EmployeeNumber": i, "TotalWorkingYears": y} for i, y in enumerate([5, 6, 30, 31])]))
        self.assertEqual(v.ValidationTools(boundary).check_career_phase(), {"rows": 0})

    def test_category_values(self):
        d = self.df.copy()
        d.loc[at(d, 100), "Department"] = "Legal"
        d.loc[at(d, 101), "OverTime"] = None
        t = self.tools(d)
        result = t.check_category_values("Department")
        self.assertEqual((self.flagged(t, result), result["invalid_values"]), ([100], ["Legal"]))
        self.assertEqual(t.check_category_values("OverTime"), {"rows": 0})          # kosong bukan urusan alat ini
        self.assertIn("no known value list", t.check_category_values("JobRole")["error"])
        self.assertIn("not in the data", t.check_category_values("Hobby")["error"])
        for column in v.CATEGORIES:
            if column in self.df.columns:
                self.assertEqual(self.tools().check_category_values(column), {"rows": 0}, column)

    def test_range(self):
        d = self.df.copy()
        d.loc[at(d, 100), "JobSatisfaction"] = 7
        d.loc[at(d, 101), "StockOptionLevel"] = -1
        t = self.tools(d)
        result = t.check_range("JobSatisfaction")
        self.assertEqual((self.flagged(t, result), result["valid_range"]), ([100], [1, 4]))
        self.assertEqual(self.flagged(t, t.check_range("StockOptionLevel")), [101])
        self.assertIn("no known range", t.check_range("MonthlyIncome")["error"])
        self.assertIn("not in the data", t.check_range("Hobby")["error"])
        edges = self.df.copy()
        edges.loc[at(edges, 100), "JobSatisfaction"], edges.loc[at(edges, 101), "JobSatisfaction"] = 1, 4
        self.assertEqual(self.tools(edges).check_range("JobSatisfaction"), {"rows": 0})

    def test_tenure_logic(self):
        for k, (smaller, larger) in enumerate(v.TENURE_ORDER):
            d = self.df.copy()
            d.loc[at(d, 110 + k), smaller] = d.loc[at(d, 110 + k), larger] + 1
            if larger == "YearsAtCompany":
                d.loc[at(d, 110 + k), "TotalWorkingYears"] = 99          # hanya pasangan ini yang dilanggar
            t = self.tools(d)
            self.assertEqual(self.flagged(t, t.check_tenure_logic()), [110 + k], smaller)
        equal = self.df.copy()
        equal["YearsAtCompany"] = equal["TotalWorkingYears"]
        equal[["YearsInCurrentRole", "YearsSinceLastPromotion", "YearsWithCurrManager"]] = 0
        self.assertEqual(self.tools(equal).check_tenure_logic(), {"rows": 0})

    def test_duplicate_ids(self):
        d = self.df.copy()
        d.loc[at(d, 100), e.ID] = 101
        t = self.tools(d)
        result = t.check_duplicate_ids()
        self.assertEqual((result["rows"], self.flagged(t, result)), (2, [101]))
        self.assertEqual(t.data_profile()["duplicate_ids"], 1)

    def test_empty(self):
        self.assertEqual(self.tools().check_empty(), {"empty_by_column": {}, "rows": 0})
        d = self.df.astype({"DistanceFromHome": float})
        d.loc[at(d, 100), "DistanceFromHome"] = np.nan
        d.loc[at(d, 3), "career_phase"] = None
        t = self.tools(d)
        result = t.check_empty()
        self.assertEqual((result["empty_by_column"], self.flagged(t, result)), ({"DistanceFromHome": 1, "career_phase": 1}, [3, 100]))

    def test_outliers(self):
        d = self.df.copy()
        d.loc[at(d, 100), "MonthlyIncome"] = 400000
        t = self.tools(d)
        result = t.outliers("MonthlyIncome")
        self.assertEqual((self.flagged(t, result), result["z_limit"]), ([100], 4.0))
        self.assertEqual(self.tools().outliers("MonthlyIncome")["rows"], 0)
        self.assertGreater(self.tools().outliers("MonthlyIncome", z="0.5")["rows"], 0)
        self.assertIn("not numeric", t.outliers("JobRole")["error"])
        self.assertIn("not in the data", t.outliers("Hobby")["error"])
        low = self.df.copy()
        low.loc[at(low, 100), "MonthlyIncome"] = -400000                 # penyimpangan ke bawah juga pencilan
        t = self.tools(low)
        self.assertEqual(self.flagged(t, t.outliers("MonthlyIncome")), [100])

    def test_outliers_in_a_nearly_constant_column_use_the_standard_deviation(self):
        t = self.tools()
        self.assertEqual(self.flagged(t, t.outliers("PerformanceRating")), [2, 3])         # 58 dari 60 bernilai 3, MAD = 0

    def test_distribution_and_row(self):
        t = self.tools()
        self.assertEqual(t.distribution("JobLevel")["max"], 3.0)
        self.assertEqual(t.distribution("OverTime"), {"top_values": {"No": 30, "Yes": 30}, "unique_values": 2})
        self.assertIn("not in the data", t.distribution("Hobby")["error"])
        row = t.get_row(3)
        self.assertEqual((row["matches"], row["row"]["EnvironmentSatisfaction"]), (1, 1))
        self.assertIsInstance(row["row"]["MonthlyIncome"], int)
        self.assertIn("not found", t.get_row(9999)["error"])

    def test_retention_indices(self):
        d = self.df.copy()
        d.loc[at(d, 2), "performance_achievement_index"] = "low"        # hitung ulang: high
        d.loc[at(d, 104), "work_flexibility_index"] = "extreme"
        t = self.tools(d)
        result = t.check_retention_indices()
        self.assertEqual(self.flagged(t, result["by_index"]["performance_achievement_index"]), [2])
        self.assertEqual(self.flagged(t, result["by_index"]["work_flexibility_index"]), [104])
        self.assertEqual(result["distribution"]["work_flexibility_index"]["extreme"], 1)
        self.assertIn("work_flexibility_index", self.tools(d.drop(columns=["work_flexibility_index"])).check_retention_indices()["error"])

    def test_proposed_features_and_feature_findings(self):
        broken = [{**SPEC[0], "formula": 'if_else(Attrition == "Yes", 1, 0)'}, SPEC[1]]
        t = self.tools(feature_spec=broken)
        self.assertIn("check_proposed_features first", t.record_feature_finding("promotion_stagnation", "guardrail_column", "high", "x")["error"])
        result = t.check_proposed_features()
        self.assertEqual((result["features"], result["features_without_error"], result["sources_not_verified"]), (2, 1, 0))
        self.assertEqual(list(result["errors_by_feature"]), ["promotion_stagnation"])
        self.assertTrue(result["errors_by_feature"]["promotion_stagnation"][0].startswith("guardrail_column: forbidden column: Attrition"))
        self.assertIn("not in the check_proposed_features result", t.record_feature_finding("made_up", "guardrail_column", "high", "x")["error"])
        self.assertIn("reported rules: []", t.record_feature_finding("relative_pay", "guardrail_column", "high", "x")["error"])
        self.assertIn("severity", t.record_feature_finding("promotion_stagnation", "guardrail_column", "tinggi", "x")["error"])
        self.assertEqual(t.findings, [])
        self.assertEqual(t.record_feature_finding("promotion_stagnation", "guardrail_column", "high", "rumus memakai label"), {"recorded": True, "findings": 1})
        self.assertEqual(t.findings[0], {"category": "proposed_feature", "column": "promotion_stagnation", "ids": [], "rule": "guardrail_column",
                                         "severity": "high", "evidence": "rumus memakai label"})
        self.assertIn("no proposed feature", self.tools().check_proposed_features()["error"])
        clean = self.tools(feature_spec=SPEC).check_proposed_features()
        self.assertEqual((clean["notes_by_feature"], clean["sources_not_verified"], clean["features_without_error"]), ({}, 1, 2))
        self.assertIn("could not run", self.tools(self.df.assign(Hobby=1), feature_spec=SPEC).check_proposed_features()["error"])

    def test_tool_list_depends_on_reference_and_feature_spec(self):
        names = lambda t: [x.name for x in v.validation_tools(t)]
        base = names(v.ValidationTools(self.df))
        self.assertNotIn("check_original_integrity", base)
        self.assertNotIn("check_proposed_features", base)
        self.assertEqual(base[-2:], ["record_finding", "finish"])
        full = names(self.tools(feature_spec=SPEC))
        self.assertEqual(full[1], "check_original_integrity")
        self.assertEqual(full[-4:], ["check_proposed_features", "record_feature_finding", "record_finding", "finish"])
        self.assertEqual(len(full), len(base) + 3)
        self.assertEqual(len(set(full)), len(full))


class TestMemory(unittest.TestCase):
    def setUp(self):
        self.pre = preprocessed()
        self.df = enriched(self.pre)
        self.df.loc[at(self.df, 100), "MonthlyIncome"] = 150000
        self.df.loc[at(self.df, 101), "MonthlyIncome"] = 400000
        self.pre.loc[at(self.pre, 100), "MonthlyIncome"] = 150000        # keduanya pencilan; 150.000 ada di data tepercaya, 400.000 tidak
        self.memory = Memory(Path(tempfile.mkdtemp()) / "m.jsonl")
        self.entry = dict(agent="validation", dataset="retention", category="other_outlier",
                          rule={"kind": "reasonable_upper_bound", "column": "MonthlyIncome", "value": 150000}, description="Pendapatan sampai 150.000 wajar.",
                          decision="accepted", reason="ada di data tepercaya", author="human", check=v.memory_check(self.pre))

    def test_check_accepts_a_bound_within_trusted_data(self):
        self.assertEqual(self.memory.write(**self.entry), {"accepted": True, "id": "M-001"})

    def test_check_rejections(self):
        cases = {"hard guardrail": {"category": "original_value_changed"}, "unknown category": {"category": "narrative"},
                 "rule kind": {"rule": {**self.entry["rule"], "kind": "ignore_all"}}, "must be a number": {"rule": {**self.entry["rule"], "value": "big"}},
                 "must be a number ": {"rule": {**self.entry["rule"], "value": True}}, "numeric column": {"rule": {**self.entry["rule"], "column": "JobRole"}},
                 "numeric column ": {"rule": {**self.entry["rule"], "column": "Hobby"}}, "decision 'accepted'": {"decision": "rejected"},
                 "exceeds the maximum": {"rule": {**self.entry["rule"], "value": 150001}}}
        for expected, change in cases.items():
            result = self.memory.write(**{**self.entry, **change})
            self.assertFalse(result["accepted"], expected)
            self.assertIn(expected.strip(), result["reason"])
        for category in v.HARD_CATEGORIES:
            self.assertIn("hard guardrail", self.memory.write(**{**self.entry, "category": category})["reason"], category)
        self.assertEqual(self.memory.entries(), [])

    def test_bound_holds_outliers_and_is_logged(self):
        t = v.ValidationTools(self.df, self.pre, memory=self.memory)
        self.assertEqual(t.refs[t.outliers("MonthlyIncome")["ref"]], [100, 101])
        self.memory.write(**self.entry)
        t = v.ValidationTools(self.df, self.pre, memory=self.memory)
        result = t.outliers("MonthlyIncome")
        self.assertEqual(t.refs[result["ref"]], [101])
        self.assertEqual(result["held_by_memory"], {"memory_entry": "M-001", "rows_held": 1, "reason": "human decision M-001: values <= 150000 are reasonable"})
        self.assertEqual(t.memory_log, [{"column": "MonthlyIncome", **result["held_by_memory"]}])
        self.assertNotIn("held_by_memory", t.outliers("PerformanceRating"))
        self.assertEqual(len(t.memory_log), 1)

    def test_latest_entry_wins_and_other_scopes_do_not_apply(self):
        self.memory.write(**self.entry)
        self.memory.write(**{**self.entry, "rule": {**self.entry["rule"], "value": 20000}})
        t = v.ValidationTools(self.df, self.pre, memory=self.memory)
        result = t.outliers("MonthlyIncome")
        self.assertEqual(t.refs[result["ref"]], [100, 101])              # batas terbaru 20.000 tidak menahan 150.000
        self.assertNotIn("held_by_memory", result)
        for scope in ({"agent": "analytics"}, {"dataset": "development"}):
            memory = Memory(Path(tempfile.mkdtemp()) / "m.jsonl")
            memory.write(**{**self.entry, **scope})
            t = v.ValidationTools(self.df, self.pre, memory=memory)
            self.assertEqual(t.refs[t.outliers("MonthlyIncome")["ref"]], [100, 101], scope)

    def test_revoked_entry_is_not_applied(self):
        self.memory.write(**self.entry)
        self.memory.revoke("M-001", "terlalu longgar", "human")
        t = v.ValidationTools(self.df, self.pre, memory=self.memory)
        self.assertEqual(t.refs[t.outliers("MonthlyIncome")["ref"]], [100, 101])

    def test_system_prompt(self):
        plain = v.ValidationTools(self.df, self.pre)
        self.assertEqual(v.system_prompt(plain), v.SYSTEM)
        self.assertEqual(v.system_prompt(v.ValidationTools(self.df, self.pre, memory=self.memory)), v.SYSTEM)       # memori kosong
        self.memory.write(**self.entry)
        text = v.system_prompt(v.ValidationTools(self.df, self.pre, feature_spec=SPEC, memory=self.memory))
        self.assertTrue(text.startswith(v.SYSTEM + v.FEATURE_RULES + v.MEMORY_HEADER))
        self.assertIn("[M-001]", text)
        self.assertIn("in Indonesian", v.SYSTEM)
        for category in v.FINDING_CATEGORIES:
            self.assertIn(category, v.SYSTEM)


def calls(*pairs):
    return Response(tool_calls=[{"name": name, "args": args} for name, args in pairs])


class TestAgent(unittest.TestCase):
    def setUp(self):
        self.pre = preprocessed()
        self.df = enriched(self.pre)
        self.df.loc[at(self.df, 101), "career_phase"] = "phase_3_31-40"
        self.out = Path(tempfile.mkdtemp())

    def run_agent(self, script, **kw):
        client = FakeProvider(script, budget=kw.pop("budget", None))
        tools, meta = v.run_agent("t", self.df, client, self.out, reference=self.pre, pause=0, **kw)
        return tools, meta, client

    def test_finding_recorded_through_ref_and_trace_written(self):
        script = [calls(("check_career_phase", {"reason": "argumen asing"}), ("check_retention_indices", {})),
                  calls(("record_finding", {"category": "career_phase_wrong", "column": "career_phase", "ref": "h1", "severity": "high", "evidence": "fase tidak cocok"}),
                        ("record_finding", {"category": "retention_index_wrong", "column": "x", "ref": "h99", "severity": "high", "evidence": "ref karangan"})),
                  calls(("finish", {"summary": "Fase karier satu karyawan salah."}))]
        tools, meta, client = self.run_agent(script)
        self.assertEqual((meta["status"], meta["steps"], meta["calls"]), ("finished", 3, 3))
        self.assertEqual(tools.findings, [{"category": "career_phase_wrong", "column": "career_phase", "ids": [101], "severity": "high", "evidence": "fase tidak cocok"}])
        self.assertEqual(tools.summary, "Fase karier satu karyawan salah.")
        trace = [json.loads(line) for line in (self.out / "trace_agent_t.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual([row["tool"] for row in trace], ["check_career_phase", "check_retention_indices", "record_finding", "record_finding", "finish"])
        self.assertIn("ignored_args", trace[0]["result"])
        self.assertIn("unknown ref", trace[3]["result"])
        self.assertEqual(client.systems[0], v.SYSTEM)
        self.assertIn(v.GOAL, client.prompts[0])
        self.assertIn('"ref": "h1"', client.prompts[1])

    def test_feature_spec_and_memory_reach_the_agent(self):
        memory = Memory(self.out / "m.jsonl")
        memory.write(agent="validation", dataset="retention", category="other_outlier", rule={"kind": "reasonable_upper_bound", "column": "MonthlyIncome", "value": 100},
                     description="d", decision="accepted", reason="r", author="human", check=v.memory_check(self.pre))
        broken = [{**SPEC[0], "formula": "Age + JobLevel"}]
        script = [calls(("check_proposed_features", {})),
                  calls(("record_feature_finding", {"feature_name": "promotion_stagnation", "rule": "guardrail_column", "severity": "high", "evidence": "memakai usia"})),
                  calls(("finish", {"summary": "s"}))]
        tools, meta, client = self.run_agent(script, feature_spec=broken, memory=memory)
        self.assertEqual(meta["status"], "finished")
        self.assertEqual([(f["category"], f["rule"]) for f in tools.findings], [("proposed_feature", "guardrail_column")])
        self.assertIn("record_feature_finding", client.systems[0])
        self.assertIn("[M-001]", client.systems[0])

    def test_loop_limits(self):
        step = calls(("data_profile", {}))
        self.assertEqual(self.run_agent([step] * 3, max_steps=2)[1]["status"], "step_limit")
        self.assertEqual(self.run_agent([step] * 3, budget=Budget(max_calls=1))[1]["status"], "stopped: BudgetExceeded")
        tools, meta, client = self.run_agent([calls(*[("data_profile", {})] * 10), calls(("finish", {"summary": "s"}))])
        self.assertIn("2 tool calls were NOT run (limit 8 per step)", client.prompts[1])

    def test_long_results_are_marked_not_cut_silently(self):
        _, _, client = self.run_agent([calls(("check_career_phase", {}), ("data_profile", {})), calls(("finish", {"summary": "s"}))])
        self.assertNotIn("TRUNCATED", client.prompts[1])                 # hasil alat biasa muat dalam batas 2.500 karakter


class TestRunChecks(unittest.TestCase):
    def setUp(self):
        self.pre = preprocessed()
        self.df = enriched(self.pre)

    def test_clean(self):
        r = v.run_checks(self.df, self.pre, SPEC)
        self.assertEqual((r["rows"], r["issues"], r["affected_rows"], r["skipped"]), (60, {}, 0, {}))
        self.assertEqual(list(r["features"]), ["promotion_stagnation", "relative_pay"])
        self.assertIsNone(v.run_checks(self.df, self.pre)["features"])

    def test_each_kind_is_reported(self):
        d = self.df.astype({"DistanceFromHome": float})
        d.loc[at(d, 100), "career_phase"] = "phase_3_31-40"
        d.loc[at(d, 102), "MonthlyIncome"] += 1
        d.loc[at(d, 103), "YearsAtCompany"] = d.loc[at(d, 103), "TotalWorkingYears"] + 5
        d.loc[at(d, 104), "JobSatisfaction"] = 7
        d.loc[at(d, 105), "DistanceFromHome"] = np.nan
        d.loc[at(d, 106), "OverTime"] = "Sometimes"
        d.loc[at(d, 107), "performance_achievement_index"] = "extreme"
        r = v.run_checks(d, self.pre)
        self.assertEqual(r["issues"], {"career_phase_wrong": [100], "empty_value": [105], "invalid_category": [106],
                                       "ordinal_range": [104], "original_value_changed": [102, 103, 104, 105, 106], "retention_index_wrong": [107],
                                       "tenure_logic": [103]})
        self.assertEqual(r["affected_rows"], 7)
        self.assertNotIn("original_value_changed", v.run_checks(d)["issues"])       # tanpa acuan tidak ada pemeriksaan integritas

    def test_outliers_only_on_request(self):
        d = self.df.copy()
        d.loc[at(d, 100), "MonthlyIncome"] = 400000
        self.assertNotIn("other_outlier", v.run_checks(d)["issues"])
        self.assertIn(100, v.run_checks(d, include_outliers=True)["issues"]["other_outlier"])

    def test_checks_that_cannot_run_are_listed(self):
        d = self.df.copy()
        d.loc[at(d, 100), e.ID] = 101
        r = v.run_checks(d, self.pre, SPEC)
        self.assertEqual((r["issues"]["duplicate_id"], r["skipped"]), ([101], {}))
        r = v.run_checks(self.df.assign(Hobby=1), feature_spec=SPEC)
        self.assertIn("Hobby", r["skipped"]["check_proposed_features"])
        r = v.run_checks(self.df.drop(columns=["career_phase"]))
        self.assertEqual(list(r["skipped"]), ["check_career_phase"])
        self.assertEqual(r["issues"], {})


COLUMNS_ROUND1 = {"fase_karier": "career_phase", "attrition_benchmark_industri": "industry_attrition_benchmark", "indeks_permintaan_pasar": "market_demand_index",
                  "indeks_capaian_kinerja": "performance_achievement_index", "indeks_fleksibilitas_kerja": "work_flexibility_index",
                  "program_retensi_disarankan": "recommended_retention_program", "program_pendamping": "supporting_program", "alasan_program": "program_reason",
                  "kolom_bukti": "evidence_columns", "status_tinjauan": "review_status"}
VALUES_ROUND1 = {"fase_1_0-5": "phase_1_0-5", "fase_2_6-30": "phase_2_6-30", "fase_3_31-40": "phase_3_31-40", "rendah": "low", "sedang": "medium", "tinggi": "high",
                 "di_luar_sampel": "outside_sample", "belum_ditinjau_manusia": "not_reviewed", "tinjau_beban_kerja": "workload_review",
                 "penguatan_budaya": "culture_strengthening", "penguatan_atasan": "manager_strengthening",
                 "pengembangan_promosi_internal": "internal_promotion_development", "kompensasi_transparan": "transparent_compensation",
                 "kerja_fleksibel_individual": "individual_flexible_work", "pengakuan_prestasi": "achievement_recognition", "tidak_ada": "none"}
FUNCTIONS_ROUND1 = {"rata(": "mean(", "median_kelompok(": "group_median(", "jika(": "if_else("}


def _renamed(text, mapping):
    if pd.isna(text):
        return text
    for old, new in mapping.items():
        text = text.replace(old, new)
    return text


@unittest.skipUnless(os.environ.get("AGENTIC_DS_RISET_WORKFLOW"), "set AGENTIC_DS_RISET_WORKFLOW ke riset/Workflow untuk uji data nyata")
class TestRound1Data(unittest.TestCase):
    """Data terkunci putaran pertama dengan nama dan nilai dipetakan: hasil harus sama dengan catatan putaran pertama."""

    def test_same_result_as_round1(self):
        w = Path(os.environ["AGENTIC_DS_RISET_WORKFLOW"])
        d = pd.read_csv(w / "output/tahap3_enrichment/retention/Dataset_2_enriched_v3.csv").rename(columns=COLUMNS_ROUND1)
        for c in ("career_phase", "market_demand_index", *e.INDEX_COLUMNS, "recommended_retention_program", "supporting_program", "review_status"):
            d[c] = d[c].map(lambda x: VALUES_ROUND1.get(x, x))
        for c in ("program_reason", "evidence_columns"):
            d[c] = d[c].map(lambda x: _renamed(x, {**COLUMNS_ROUND1, **VALUES_ROUND1}))
        spec = [{"name": f["nama"], "formula": _renamed(f["rumus"], FUNCTIONS_ROUND1), "theory": f["dasar_teori"], "reason": f["alasan"],
                 "columns_used": f["kolom_dipakai"], "uses_group_median": f["pakai_median_kelompok"], "source_status": "unverified"}
                for f in json.loads((w / "output/tahap3_enrichment/retention/retention_feature_spec_v1.json").read_text(encoding="utf-8"))]
        # kolom program putaran pertama bukan isi tahap 3 lagi (S7); temuan program karyawan 714 (HC1-038) kini di luar Validation
        r = v.run_checks(d.drop(columns=e.PROGRAM_COLUMNS), pd.read_csv(w / "output/tahap2_preprocessing/Dataset_2_preprocessed.csv"), spec)
        self.assertEqual((r["rows"], r["issues"], r["skipped"]), (1470, {}, {}))
        self.assertEqual(len(r["features"]), 10)
        self.assertEqual([row for rows in r["features"].values() for row in rows if row[0] == "error"], [])


if __name__ == "__main__":
    unittest.main()
