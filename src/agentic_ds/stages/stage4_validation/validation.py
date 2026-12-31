"""Tahap 4: pemeriksa hasil Enrichment dan Validation Agent (alat deterministik, temuan dicatat lewat `ref`).

Hubungan fitur dengan `Attrition` sengaja tidak dihitung (HC1-041). Pemeriksa fitur sama dengan yang dipakai Enrichment, jadi bukan
penilaian independen atas mutu isi; alat hanya menangkap jenis kesalahan yang sudah dikenal."""
from __future__ import annotations

import collections
from typing import Callable, Optional

import numpy as np
import pandas as pd

from agentic_ds.common.agent_loop import run_agent_loop
from agentic_ds.common.findings import SEVERITIES, EVIDENCE_LIMIT, FindingRecorder
from agentic_ds.common.llm import Tool
from agentic_ds.common.text import truncate_marked
from agentic_ds.common import web_page as wp
from agentic_ds.stages.stage3_enrichment import enrichment, onet
from agentic_ds.stages.stage3_enrichment import external_context as xc

ID, LABEL = enrichment.ID, enrichment.LABEL
AGENT, ANALYSIS = "validation", "retention"
ORDINAL = {"Education": (1, 5), "EnvironmentSatisfaction": (1, 4), "JobInvolvement": (1, 4), "JobLevel": (1, 5), "JobSatisfaction": (1, 4),
           "PerformanceRating": (1, 4), "RelationshipSatisfaction": (1, 4), "StockOptionLevel": (0, 3), "WorkLifeBalance": (1, 4)}
CATEGORIES = {"BusinessTravel": {"Non-Travel", "Travel_Rarely", "Travel_Frequently"}, "Department": {"Sales", "Research & Development", "Human Resources"},
              "OverTime": {"Yes", "No"}, LABEL: {"Yes", "No"}, "Gender": {"Male", "Female"}, "MaritalStatus": {"Single", "Married", "Divorced"},
              "EducationField": {"Life Sciences", "Medical", "Marketing", "Technical Degree", "Human Resources", "Other"},
              "career_phase": set(enrichment.CAREER_PHASES)}
TENURE_ORDER = [("YearsAtCompany", "TotalWorkingYears"), ("YearsInCurrentRole", "YearsAtCompany"),
                ("YearsSinceLastPromotion", "YearsAtCompany"), ("YearsWithCurrManager", "YearsAtCompany")]      # kiri tidak boleh melebihi kanan
SOFT_CATEGORIES = ["other_outlier"]                                   # hanya ini yang boleh ditahan memori
HARD_CATEGORIES = ["career_phase_wrong", "original_value_changed", "tenure_logic", "ordinal_range", "duplicate_id",
                   "empty_value", "invalid_category", "retention_index_wrong"]
FINDING_CATEGORIES = HARD_CATEGORIES + SOFT_CATEGORIES
FEATURE_FINDING = "proposed_feature"
NOTE_THRESHOLD = 0.9                                                  # |r| di atas ini dicatat untuk HC1; bukan penolakan
OUTLIER_Z = 4.0


def default_folds(n: int, splits: int = 5, repeats: int = 3, seed: int = 42) -> list:
    """Lipatan acak (latih, uji) tanpa membaca label; cukup untuk memeriksa fitur terhingga saat acuannya hanya lipatan latih."""
    rng = np.random.default_rng(seed)
    folds = []
    for _ in range(repeats):
        parts = np.array_split(rng.permutation(n), splits)
        folds += [(np.sort(np.concatenate(parts[:i] + parts[i + 1:])), np.sort(parts[i])) for i in range(splits)]
    return folds


def _values(formula, df, vocab):
    try:
        return enrichment.evaluate_formula(formula, df, vocab)
    except enrichment.FormulaError:
        return None


def check_feature_spec(spec: list[dict], df: pd.DataFrame, folds: Optional[list] = None,
                       vocab: Optional[enrichment.FeatureVocabulary] = None) -> dict:
    """Memeriksa ulang spesifikasi fitur domain. Mengembalikan {nama: [(tingkat, aturan, pesan)]}; `error` = tidak layak diteruskan,
    `note` = informasi untuk manusia di HC1."""
    vocab = enrichment.build_vocabulary(df) if vocab is None else vocab
    folds = default_folds(len(df)) if folds is None else folds
    computed = {f["name"]: _values(f["formula"], df, vocab) for f in spec}
    shuffled = df.assign(**{LABEL: df[LABEL].sample(frac=1, random_state=0).values}) if LABEL in df.columns else None
    findings = {f["name"]: [] for f in spec}
    for i, f in enumerate(spec):
        name, out = f["name"], findings[f["name"]]
        if any(g["name"] == name for g in spec[:i]):
            out.append(("error", "name", f"name '{name}' appears more than once in the specification"))
            continue
        try:
            v, info = enrichment.evaluate_formula(f["formula"], df, vocab)
        except enrichment.FormulaError as e:
            out.append(("error", "guardrail_column" if e.guardrail else "formula", str(e)))
            continue
        if sorted(f.get("columns_used", [])) != info["columns"]:
            out.append(("error", "specification", f"columns_used {f.get('columns_used')} differs from the parsed formula {info['columns']}"))
        if bool(f.get("uses_group_median")) != info["group_median"]:
            out.append(("error", "specification", "uses_group_median does not match the formula"))
        earlier = {g["name"]: computed[g["name"]] for g in spec[:i] if computed[g["name"]] is not None}
        problems = enrichment.check_feature(name, f["formula"], f.get("theory", ""), f.get("reason", ""), df.drop(columns=[name], errors="ignore"),
                                            vocab, earlier)[0]
        out += [("error", rule, message) for rule, message in problems]
        bad = 0
        for train, test in folds:
            ref = df.iloc[train]
            parts = [enrichment.evaluate_formula(f["formula"], part, vocab, ref=ref)[0] for part in (ref, df.iloc[test])]
            bad += int(not all(np.isfinite(p).all() for p in parts))
        if bad:
            out.append(("error", "fold", f"not finite in {bad} of {len(folds)} folds when group_median comes from the training fold only"))
        if shuffled is not None and not np.allclose(enrichment.evaluate_formula(f["formula"], shuffled, vocab)[0].values, v.values, equal_nan=True):
            out.append(("error", "label", f"values change when {LABEL} is shuffled"))
        similar = [(c, abs(v.corr(df[c].astype(float)))) for c in vocab.numeric]
        similar = [f"{c} (|r| = {r:.2f})" for c, r in similar if pd.notna(r) and r > NOTE_THRESHOLD]
        if similar:
            out.append(("note", "similar_column", "similar to original column: " + ", ".join(similar)))
        for other, values in computed.items():
            if other != name and values is not None:
                r = abs(v.corr(values[0]))
                if pd.notna(r) and r > NOTE_THRESHOLD:
                    out.append(("note", "similar_feature", f"similar to feature {other} (|r| = {r:.2f})"))
        if f.get("source_status") != "verified":
            out.append(("note", "source", "theory source not verified by a human: " + truncate_marked(f.get("theory", ""), 160)))
    return findings


def check_context(table: dict, matches: dict, fetch: Callable[[str], dict]) -> dict:
    """Pemeriksaan ulang tabel konteks terhadap tabel padanan terkunci dan halaman O*NET yang sama, dengan pemeriksa catatan agen.
    Benar tidaknya isi tetap dinilai manusia di HC1. Mengembalikan {"pairs", "records", "unavailable", "issues"}."""
    records = {(r["department"], r["job_role"]): r for r in table.get("records") or []}
    unavailable = {(u["department"], u["job_role"]): u for u in table.get("unavailable") or []}
    issues = {}
    for key, code in matches.items():
        k = xc.pair_key(*key)
        if key in records and key in unavailable:
            issues[k] = ["pair is both recorded and marked unavailable"]
        elif key in unavailable:
            continue
        elif key not in records:
            issues[k] = ["pair has no record and is not marked unavailable"]
        else:
            r, problems = records[key], []
            if r.get("source_url") != onet.summary_url(code):
                problems.append("source_url does not match the locked occupation code")
            if not r.get("retrieved_date"):
                problems.append("retrieved_date is missing")
            try:
                problems += xc.check_record(r, onet.parse_summary(fetch(onet.summary_url(code))["html"]), code)
            except wp.PageError as e:
                problems.append(f"page could not be read again: {e.reason}")
            if problems:
                issues[k] = problems
    for key in sorted((set(records) | set(unavailable)) - set(matches)):
        issues[xc.pair_key(*key)] = ["pair is not in the locked match table"]
    return {"pairs": len(matches), "records": len(records), "unavailable": [xc.pair_key(*k) for k in unavailable], "issues": issues}


def memory_check(reference: pd.DataFrame) -> Callable[[dict], Optional[str]]:
    """`check` untuk `Memory.write`. `reference`: data tepercaya (hasil Pre-processing) yang membatasi nilai `reasonable_upper_bound`."""
    def check(entry: dict) -> Optional[str]:
        rule, category = entry["rule"], entry["category"]
        if category in HARD_CATEGORIES:
            return f"category '{category}' is a hard guardrail and cannot be suppressed by memory"
        if category not in SOFT_CATEGORIES:
            return f"unknown category '{category}'; allowed: {SOFT_CATEGORIES}"
        if rule.get("kind") != "reasonable_upper_bound":
            return "rule kind must be reasonable_upper_bound"
        column, value = rule.get("column"), rule.get("value")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return "rule value must be a number"
        if column not in reference.columns or not pd.api.types.is_numeric_dtype(reference[column]):
            return f"rule column must be a numeric column of the trusted data: {column}"
        if entry["decision"] != "accepted":
            return "an upper bound records values a human accepted as reasonable (decision 'accepted')"
        if value > reference[column].max():
            return f"bound {value} exceeds the maximum of the trusted data ({reference[column].max()})"
        return None
    return check


class ValidationTools(FindingRecorder):
    """`reference`: dataset utama hasil Pre-processing dengan urutan baris yang sama; None = tanpa pemeriksaan integritas."""

    def __init__(self, df: pd.DataFrame, reference: pd.DataFrame = None, feature_spec: list[dict] = None, memory=None, original_columns=None):
        super().__init__(FINDING_CATEGORIES)
        self.df, self.reference, self.feature_spec, self.memory = df, reference, feature_spec, memory
        self.original_columns = list(original_columns) if original_columns is not None else (list(reference.columns) if reference is not None else [])
        self.memory_log, self.feature_report = [], None

    def _result(self, count, ids, **extra):
        ids = [int(i) for i in ids]
        return {"rows": int(count), "ref": self.store(ids), "example_ids": sorted(set(ids))[:5], **extra}

    def _flagged(self, mask, **extra):
        return self._result(mask.sum(), self.df.loc[mask, ID], **extra) if mask.any() else {"rows": 0}

    def _missing(self, *columns):
        absent = [c for c in columns if c not in self.df.columns]
        return {"error": f"column not in the data: {absent}"} if absent else None

    def data_profile(self):
        d = self.df
        return {"rows": len(d), "columns": list(d.columns), "numeric_columns": list(d.select_dtypes("number").columns),
                "text_columns": list(d.select_dtypes(exclude="number").columns),
                "empty_by_column": {k: int(v) for k, v in d.isna().sum().items() if v}, "duplicate_ids": int(d[ID].duplicated().sum()),
                "has_reference": self.reference is not None, "has_feature_spec": bool(self.feature_spec)}

    def check_original_integrity(self):
        if self.reference is None:
            return {"error": "tool not available: no trusted reference data"}
        if len(self.reference) != len(self.df):
            return {"error": "row count differs from the reference"}
        if (e := self._missing(*self.original_columns)):
            return e
        changed = {}
        for c in self.original_columns:
            a, b = self.df[c].reset_index(drop=True), self.reference[c].reset_index(drop=True)
            differs = ~((a == b) | (a.isna() & b.isna()))
            if differs.any():
                changed[c] = self._result(differs.sum(), self.df.loc[differs.values, ID])
        return {"columns_changed": changed, **({} if changed else {"note": "all original columns equal the reference"})}

    def check_career_phase(self):
        if (e := self._missing("career_phase", "TotalWorkingYears")):
            return e
        expected = pd.cut(self.df["TotalWorkingYears"], bins=[-1, 5, 30, 100], labels=enrichment.CAREER_PHASES).astype(str)
        return self._flagged(expected != self.df["career_phase"].astype(str))

    def check_category_values(self, column):
        if (e := self._missing(column)):
            return e
        if column not in CATEGORIES:
            return {"error": f"no known value list for '{column}'; columns with one: {sorted(CATEGORIES)}"}
        s = self.df[column]
        invalid = ~s.isin(CATEGORIES[column]) & s.notna()
        return self._flagged(invalid, invalid_values=sorted(map(str, s[invalid].unique()))[:5])

    def check_range(self, column):
        if (e := self._missing(column)):
            return e
        if column not in ORDINAL:
            return {"error": f"no known range for '{column}'; columns with one: {sorted(ORDINAL)}"}
        low, high = ORDINAL[column]
        s = self.df[column]
        return self._flagged(((s < low) | (s > high)) & s.notna(), valid_range=[low, high])

    def check_tenure_logic(self):
        if (e := self._missing(*{c for pair in TENURE_ORDER for c in pair})):
            return e
        d = self.df
        mask = pd.Series(False, index=d.index)
        for smaller, larger in TENURE_ORDER:
            mask |= d[smaller] > d[larger]
        return self._flagged(mask)

    def check_duplicate_ids(self):
        return self._flagged(self.df[ID].duplicated(keep=False))

    def check_empty(self):
        empty = self.df.isna()
        return {"empty_by_column": {k: int(v) for k, v in empty.sum().items() if v}, **self._flagged(empty.any(axis=1))}

    def outliers(self, column, z=OUTLIER_Z):
        if (e := self._missing(column)):
            return e
        s, z = pd.to_numeric(self.df[column], errors="coerce"), float(z)
        if s.notna().sum() < 10:
            return {"error": f"column '{column}' is not numeric"}
        median = s.median()
        spread = (s - median).abs().median() * 1.4826 or (s.std() or 1.0)
        mask = (s - median).abs() / spread > z
        held = {}
        rules = [e for e in self.memory.rules(AGENT, ANALYSIS, "reasonable_upper_bound") if e["rule"].get("column") == column] if self.memory else []
        if rules:
            entry = rules[-1]
            hold = mask & (s <= entry["rule"]["value"])
            if hold.any():
                held = {"memory_entry": entry["id"], "rows_held": int(hold.sum()),
                        "reason": f"human decision {entry['id']}: values <= {entry['rule']['value']} are reasonable"}
                self.memory_log.append({"column": column, **held})
                mask &= ~hold
        return {"median": float(median), "z_limit": z, **({"held_by_memory": held} if held else {}), **self._flagged(mask)}

    def distribution(self, column):
        if (e := self._missing(column)):
            return e
        s = self.df[column]
        if pd.api.types.is_numeric_dtype(s):
            return {k: (None if pd.isna(v) else round(float(v), 3)) for k, v in s.describe().items()}
        return {"top_values": {str(k): int(v) for k, v in s.value_counts().head(8).items()}, "unique_values": int(s.nunique())}

    def get_row(self, employee_number):
        rows = self.df[self.df[ID] == int(employee_number)]
        if not len(rows):
            return {"error": "employee_number not found"}
        return {"matches": len(rows), "row": {k: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v)) for k, v in rows.iloc[0].items()}}

    def check_retention_indices(self):
        if (e := self._missing(*enrichment.INDEX_COLUMNS)):
            return e
        d = self.df
        expected = {"performance_achievement_index": d.apply(enrichment.performance_index, axis=1),
                    "work_flexibility_index": d.apply(enrichment.flexibility_index, axis=1)}
        return {"by_index": {c: self._flagged(expected[c].astype(str) != d[c].astype(str)) for c in enrichment.INDEX_COLUMNS},
                "distribution": {c: {str(k): int(v) for k, v in d[c].value_counts().items()} for c in enrichment.INDEX_COLUMNS}}

    def check_proposed_features(self):
        if not self.feature_spec:
            return {"error": "no proposed feature specification in this round"}
        try:
            report = check_feature_spec(self.feature_spec, self.df)
        except ValueError as e:
            return {"error": f"feature check could not run: {e}"}
        self.feature_report = report
        with_errors = {name: [f"{rule}: {truncate_marked(message, 120)}" for level, rule, message in rows if level == "error"] for name, rows in report.items()}
        notes = {name: [f"{rule}: {truncate_marked(message, 120)}" for level, rule, message in rows if level == "note" and rule != "source"]
                 for name, rows in report.items()}
        return {"features": len(report), "errors_by_feature": {n: v for n, v in with_errors.items() if v},
                "notes_by_feature": {n: v for n, v in notes.items() if v},
                "features_without_error": sum(not v for v in with_errors.values()),
                "sources_not_verified": sum(rule == "source" for rows in report.values() for _, rule, _ in rows)}

    def record_feature_finding(self, feature_name, rule, severity, evidence):
        if self.feature_report is None:
            return {"error": "call check_proposed_features first"}
        if feature_name not in self.feature_report:
            return {"error": f"feature '{feature_name}' is not in the check_proposed_features result"}
        reported = sorted({r for _, r, _ in self.feature_report[feature_name]})
        if rule not in reported:
            return {"error": f"rule '{rule}' was not reported for this feature; reported rules: {reported}"}
        if severity not in SEVERITIES:
            return {"error": f"severity must be one of {list(SEVERITIES)}"}
        self.findings.append({"category": FEATURE_FINDING, "column": feature_name, "ids": [], "rule": rule, "severity": severity,
                              "evidence": truncate_marked(evidence, EVIDENCE_LIMIT)})
        return {"recorded": True, "findings": len(self.findings)}


def validation_tools(t: ValidationTools) -> list[Tool]:
    column = {"type": "object", "properties": {"column": {"type": "string", "description": "column name"}}, "required": ["column"]}
    text = {"type": "string"}
    tools = [
        Tool("data_profile", "Structure of the data: rows, columns, empty cells per column, duplicate ids, whether reference data and a feature "
             "specification are available.", {}, t.data_profile),
        Tool("check_career_phase", "Check career_phase against TotalWorkingYears (<=5, 6-30, >=31).", {}, t.check_career_phase),
        Tool("check_category_values", "Check a categorical column against its valid values (" + ", ".join(CATEGORIES) + ").", column, t.check_category_values),
        Tool("check_range", "Check an ordinal column against its valid range (" + ", ".join(ORDINAL) + ").", column, t.check_range),
        Tool("check_tenure_logic", "Check tenure consistency: YearsAtCompany <= TotalWorkingYears, and years in role, since promotion, and with "
             "manager <= YearsAtCompany.", {}, t.check_tenure_logic),
        Tool("check_duplicate_ids", "Check for duplicate EmployeeNumber.", {}, t.check_duplicate_ids),
        Tool("check_empty", "Check empty cells per column and the rows affected.", {}, t.check_empty),
        Tool("outliers", "Find numeric outliers in one column (robust z-score, MAD). An outlier is not necessarily wrong; natural values can be extreme.",
             {"type": "object", "properties": {"column": text, "z": {"type": "number", "description": f"z limit, default {OUTLIER_Z:g}"}},
              "required": ["column"]}, t.outliers),
        Tool("distribution", "Summary statistics of one column (numeric: describe; text: top values).", column, t.distribution),
        Tool("get_row", "Get one full row by EmployeeNumber.",
             {"type": "object", "properties": {"employee_number": {"type": "integer"}}, "required": ["employee_number"]}, t.get_row),
        Tool("check_retention_indices", "Check the two Enrichment indices (performance_achievement_index, work_flexibility_index) by recomputing "
             "them from the original columns with the Enrichment rules.", {}, t.check_retention_indices),
    ]
    if t.reference is not None:
        tools.insert(1, Tool("check_original_integrity", "Compare original columns with the trusted preprocessed data; returns the columns and rows "
                             "that differ.", {}, t.check_original_integrity))
    if t.feature_spec:
        tools += [
            Tool("check_proposed_features", "Check the domain feature specification proposed by the Enrichment Agent: formulas are recomputed "
                 "(forbidden column, non-finite, constant, column copy, duplicate, per fold, independent of the label). Errors block a feature; notes "
                 "are information for the human reviewer.", {}, t.check_proposed_features),
            Tool("record_feature_finding", "Record a finding about one proposed feature. feature_name and rule must be exactly as reported by "
                 "check_proposed_features.",
                 {"type": "object", "properties": {"feature_name": text, "rule": text, "severity": {"type": "string", "enum": list(SEVERITIES)},
                                                   "evidence": {"type": "string", "description": "short evidence, written in Indonesian"}},
                  "required": ["feature_name", "rule", "severity", "evidence"]}, t.record_feature_finding),
        ]
    return tools + t.recorder_tools()


SYSTEM = f"""You are the Validation Agent for enriched HR data (main dataset: original IBM HR columns plus Enrichment results). Your goal: find data errors with evidence, record them as findings, then hand over to a human.
The Enrichment results are: career_phase and two rule-based indices (performance_achievement_index, work_flexibility_index) for every employee.
Rules:
- Start with data_profile, choose the relevant checks, and look deeper into suspicious signals.
- Save steps: call SEVERAL tools in one step (e.g. all relevant category or range checks) and do not repeat a tool with the same arguments. The step budget is limited.
- Check the Enrichment results with check_career_phase and check_retention_indices.
- Also check large numeric columns (e.g. income) for implausible values, not only the domain rules.
- Record a finding only when a tool gives evidence, using the `ref` from that tool result. Never invent ids or numbers.
- A numeric outlier is not necessarily wrong (natural values can be extreme); record it only when the value is implausible against the distribution and the other columns.
- You do not change the data. When every quality category is checked, call `finish`.
- Write the evidence of each finding and the finish summary in Indonesian, because a human reviewer reads them. The summary states what was checked, the findings (including the Enrichment results), and whether the data is ready to be locked.
- Finding categories: {", ".join(FINDING_CATEGORIES)}."""
FEATURE_RULES = """
- This round also has a domain feature specification proposed by the Enrichment Agent. Check it with check_proposed_features and record every reported error with record_feature_finding (feature_name and rule exactly as reported). Notes are information for the human reviewer, not errors; mention them in the summary."""
MEMORY_HEADER = ("\n\nPREVIOUS HUMAN DECISIONS (follow them; they apply to reporting soft findings, never to hard guardrails such as data "
                 "integrity):\n")
GOAL = "Check the data and find errors."


def system_prompt(t: ValidationTools) -> str:
    remembered = t.memory.context_text(AGENT, ANALYSIS) if t.memory is not None else ""
    return SYSTEM + (FEATURE_RULES if t.feature_spec else "") + (MEMORY_HEADER + remembered if remembered else "")


def run_agent(name, df: pd.DataFrame, client, out_dir, reference: pd.DataFrame = None, feature_spec: list[dict] = None, memory=None,
              max_steps=30, pause=4.0, sleep=None):
    """Mengembalikan (alat, meta). `client` membawa anggarannya sendiri."""
    t = ValidationTools(df, reference, feature_spec, memory)
    meta = run_agent_loop(name=name, client=client, tools=validation_tools(t), system=system_prompt(t), goal=GOAL,
                          is_done=lambda: t.summary is not None, out_dir=out_dir, max_steps=max_steps, tool_limit=8, result_limit=2500,
                          pause=pause, sleep=sleep)
    return t, meta


def run_checks(df: pd.DataFrame, reference: pd.DataFrame = None, feature_spec: list[dict] = None, include_outliers: bool = False) -> dict:
    """Semua pemeriksaan deterministik tanpa model, untuk laporan tahap 4 dan pembanding agen. Pencilan tidak ikut kecuali diminta
    karena butuh penilaian. Mengembalikan {"rows", "issues": {jenis: [EmployeeNumber]}, "affected_rows", "features", "skipped"}."""
    t = ValidationTools(df, reference, feature_spec)
    issues, skipped = collections.defaultdict(set), {}

    def collect(tool: str, kind: str, result: dict):
        if "error" in result:
            skipped[tool] = result["error"]
        elif result.get("ref"):
            issues[kind] |= set(t.refs[result["ref"]])

    if reference is not None:
        r = t.check_original_integrity()
        collect("check_original_integrity", "original_value_changed", r)
        for part in r.get("columns_changed", {}).values():
            collect("check_original_integrity", "original_value_changed", part)
    collect("check_career_phase", "career_phase_wrong", t.check_career_phase())
    for c in CATEGORIES:
        if c in df.columns:
            collect("check_category_values", "invalid_category", t.check_category_values(c))
    for c in ORDINAL:
        if c in df.columns:
            collect("check_range", "ordinal_range", t.check_range(c))
    collect("check_tenure_logic", "tenure_logic", t.check_tenure_logic())
    collect("check_duplicate_ids", "duplicate_id", t.check_duplicate_ids())
    collect("check_empty", "empty_value", t.check_empty())
    r = t.check_retention_indices()
    collect("check_retention_indices", "retention_index_wrong", r)
    for part in r.get("by_index", {}).values():
        collect("check_retention_indices", "retention_index_wrong", part)
    if include_outliers:
        for c in df.select_dtypes("number").columns:
            if c != ID:
                collect("outliers", "other_outlier", t.outliers(c))
    features = None
    if feature_spec:
        try:
            features = check_feature_spec(feature_spec, df)
        except ValueError as e:
            skipped["check_proposed_features"] = str(e)
    return {"rows": len(df), "issues": {k: sorted(v) for k, v in sorted(issues.items())},
            "affected_rows": len(set().union(*issues.values())) if issues else 0,
            "features": features, "skipped": skipped}
