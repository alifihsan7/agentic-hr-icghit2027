"""Tahap 3: pengayaan aturan dan Enrichment Agent fase fitur domain (fase konteks ada di `external_context.py`).

Aturan: `career_phase` dan dua indeks (HC1-028).
Agen mengusulkan rumus dalam bahasa terbatas (HC1-041); kode mem-parse, menghitung, dan memagari. Model tidak pernah melihat `Attrition`."""
from __future__ import annotations

import ast
import functools
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from agentic_ds.common.agent_loop import run_agent_loop
from agentic_ds.common.llm import Tool

ID = "EmployeeNumber"
LABEL = "Attrition"
SENSITIVE = ["Age", "Gender", "MaritalStatus"]                       # HC1-006: hanya audit fairness

# Patokan departemen tanpa sumber terverifikasi; tidak dibuat lagi sejak 2026-12-05, tetap dilarang karena data terkunci lama
# (mis. main_dataset_v1) memuatnya.
UNSOURCED_COLUMNS = ["industry_attrition_benchmark", "market_demand_index"]
CAREER_PHASES = ["phase_1_0-5", "phase_2_6-30", "phase_3_31-40"]
INDEX_COLUMNS = ["performance_achievement_index", "work_flexibility_index"]
# Kolom program retensi dari Analytics; tetap dilarang sebagai fitur dan bahan graf karena data terkunci lama memuatnya.
PROGRAM_COLUMNS = ["recommended_retention_program", "supporting_program", "program_reason", "evidence_columns", "review_status"]
RULE_COLUMNS = ["career_phase"] + INDEX_COLUMNS
NOT_MODEL_FEATURES = INDEX_COLUMNS + PROGRAM_COLUMNS                 # HC1-035: bukan fitur model dan bukan bahan graf
PAIR = ["Department", "JobRole"]                                       # satuan jabatan: Manager ada di tiga departemen
DEVELOPMENT_INDICATORS = ["training_gap", "career_velocity"]          # masuk graf untuk fase Development, bukan fitur model Retention


def performance_index(r) -> str:
    if r["PerformanceRating"] == 4 and r["JobInvolvement"] >= 3:
        return "high"
    if r["PerformanceRating"] == 3 and r["JobInvolvement"] <= 2:
        return "low"
    return "medium"


def flexibility_index(r) -> str:
    if r["WorkLifeBalance"] >= 3 and r["OverTime"] == "No" and r["BusinessTravel"] != "Travel_Frequently":
        return "high"
    if r["WorkLifeBalance"] <= 2 and (r["OverTime"] == "Yes" or r["BusinessTravel"] == "Travel_Frequently"):
        return "low"
    return "medium"


def enrich_rules(df: pd.DataFrame) -> pd.DataFrame:
    """Kolom aturan pada salinan dataset utama hasil Pre-processing."""
    d = df.copy()
    d["career_phase"] = pd.cut(d["TotalWorkingYears"], bins=[-1, 5, 30, 100], labels=CAREER_PHASES).astype(str)
    d["performance_achievement_index"] = d.apply(performance_index, axis=1)
    d["work_flexibility_index"] = d.apply(flexibility_index, axis=1)
    return d


def development_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Indikator Development tanpa label. `training_gap`: median `TrainingTimesLastYear` pasangan jabatan dikurangi nilai karyawan
    (positif = di bawah rekan sejabatan). `career_velocity`: (`JobLevel` - 1) / max(`TotalWorkingYears`, 1)."""
    d = df.copy()
    d["training_gap"] = d.groupby(PAIR)["TrainingTimesLastYear"].transform("median") - d["TrainingTimesLastYear"]
    d["career_velocity"] = ((d["JobLevel"] - 1) / d["TotalWorkingYears"].clip(lower=1)).round(4)
    return d


def enrich(df: pd.DataFrame) -> pd.DataFrame:
    """Seluruh kolom kode Enrichment fase 1: kolom aturan lalu indikator Development."""
    return development_indicators(enrich_rules(df))


def _str(description):
    return {"type": "string", "description": description}


# Agen fitur domain: bahasa rumus terbatas, di-parse dengan ast dan dievaluasi sendiri (tanpa eval/exec).
FEATURE_FORBIDDEN = {ID, LABEL, *SENSITIVE, *RULE_COLUMNS, *UNSOURCED_COLUMNS, *PROGRAM_COLUMNS, *DEVELOPMENT_INDICATORS}
COLUMN_MEANINGS = {
    "BusinessTravel": "business travel frequency", "DailyRate": "daily rate", "Department": "department", "DistanceFromHome": "distance from home to office",
    "Education": "education level (1 below college to 5 doctor)", "EducationField": "field of education",
    "EnvironmentSatisfaction": "work environment satisfaction (1 low to 4 very high)", "HourlyRate": "hourly rate",
    "JobInvolvement": "job involvement (1 to 4)", "JobLevel": "job level (1 to 5)", "JobRole": "job role",
    "JobSatisfaction": "job satisfaction (1 to 4)", "MonthlyIncome": "monthly income", "MonthlyRate": "monthly rate",
    "NumCompaniesWorked": "number of previous companies", "OverTime": "overtime", "PercentSalaryHike": "latest salary hike (percent)",
    "PerformanceRating": "performance rating (1 to 4)", "RelationshipSatisfaction": "work relationship satisfaction (1 to 4)",
    "StockOptionLevel": "stock option level (0 to 3)", "TotalWorkingYears": "total working years", "TrainingTimesLastYear": "trainings last year",
    "WorkLifeBalance": "work-life balance (1 bad to 4 best)", "YearsAtCompany": "years at this company",
    "YearsInCurrentRole": "years in current role", "YearsSinceLastPromotion": "years since last promotion", "YearsWithCurrManager": "years with current manager",
}
FUNCTIONS = {"mean": "mean(a, b, ...): row-wise mean of two or more numeric expressions",
             "group_median": "group_median(numeric_column, group_column): median of numeric_column within the row's group (computed from the training fold during evaluation)",
             "if_else": "if_else(condition, a, b): a where condition is true, otherwise b"}
MAX_FORMULA_LENGTH = 300
MAX_GROUP_VALUES = 20
PARENTHESES_HINT = ("& and | bind BEFORE comparisons, so every combined comparison needs parentheses, "
                    "e.g. (OverTime == \"Yes\") & (WorkLifeBalance <= 2); if_else conditions and & | operands must be comparisons")
NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_]{2,40}$")
COPY_THRESHOLD = 0.98
MIN_FEATURES, MAX_FEATURES = 5, 12


class FormulaError(ValueError):
    guardrail = False


class GuardrailError(FormulaError):
    guardrail = True


@dataclass
class FeatureVocabulary:
    columns: list
    numeric: list
    categories: dict
    forbidden: set = field(default_factory=lambda: set(FEATURE_FORBIDDEN))

    def meaning(self, column):
        return COLUMN_MEANINGS[column]


def build_vocabulary(df: pd.DataFrame) -> FeatureVocabulary:
    """Kolom asli dataset utama tanpa label, atribut sensitif, ID, dan kolom hasil pengayaan; semua harus punya arti di COLUMN_MEANINGS."""
    columns = [c for c in df.columns if c not in FEATURE_FORBIDDEN]
    unknown = sorted(set(columns) - set(COLUMN_MEANINGS))
    if unknown:
        raise ValueError(f"columns without a meaning: {unknown}")
    numeric = [c for c in columns if pd.api.types.is_numeric_dtype(df[c])]
    return FeatureVocabulary(columns=columns, numeric=numeric, categories={c: sorted(df[c].unique()) for c in columns if c not in numeric})


def _num(v):
    if isinstance(v, str):
        raise FormulaError(f"text '{v}' may only be compared with a categorical column (== or !=)")
    if isinstance(v, pd.Series):
        if pd.api.types.is_bool_dtype(v):
            return v.astype(int)
        if not pd.api.types.is_numeric_dtype(v):
            raise FormulaError(f"categorical column '{v.name}' cannot be used in arithmetic; compare it with a value, e.g. OverTime == \"Yes\"")
    return v


def _bool(v):
    if not (isinstance(v, pd.Series) and pd.api.types.is_bool_dtype(v)):
        raise FormulaError(PARENTHESES_HINT)
    return v


def _column(name, vocab: FeatureVocabulary, info) -> str:
    if name in vocab.forbidden:
        raise GuardrailError(f"forbidden column: {name}")
    if name not in vocab.columns:
        raise FormulaError(f"unknown column: {name}")
    info["columns"].add(name)
    return name


_ARITHMETIC = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b}
_COMPARE = {ast.Lt: lambda a, b: a < b, ast.LtE: lambda a, b: a <= b, ast.Gt: lambda a, b: a > b, ast.GtE: lambda a, b: a >= b,
            ast.Eq: lambda a, b: a == b, ast.NotEq: lambda a, b: a != b}


def _eval(n, df, ref, vocab: FeatureVocabulary, info):
    if isinstance(n, ast.Constant):
        if isinstance(n.value, bool) or not isinstance(n.value, (int, float, str)):
            raise FormulaError(f"constant not allowed: {n.value!r}")
        return n.value
    if isinstance(n, ast.Name):
        return df[_column(n.id, vocab, info)]
    if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
        return -_num(_eval(n.operand, df, ref, vocab, info))
    if isinstance(n, ast.BinOp):
        a, b = _eval(n.left, df, ref, vocab, info), _eval(n.right, df, ref, vocab, info)
        if type(n.op) in _ARITHMETIC:
            return _ARITHMETIC[type(n.op)](_num(a), _num(b))
        if isinstance(n.op, (ast.BitAnd, ast.BitOr)):
            a, b = _bool(a), _bool(b)
            return (a & b) if isinstance(n.op, ast.BitAnd) else (a | b)
        raise FormulaError(f"operator not allowed: {type(n.op).__name__}")
    if isinstance(n, ast.BoolOp):
        values = [_bool(_eval(v, df, ref, vocab, info)) for v in n.values]
        return functools.reduce((lambda x, y: x & y) if isinstance(n.op, ast.And) else (lambda x, y: x | y), values)
    if isinstance(n, ast.Compare):
        if len(n.ops) != 1:
            raise FormulaError("only one comparison per expression. " + PARENTHESES_HINT)
        a, b = _eval(n.left, df, ref, vocab, info), _eval(n.comparators[0], df, ref, vocab, info)
        op = type(n.ops[0])
        text = isinstance(a, str) or isinstance(b, str)
        categorical = [v for v in (a, b) if isinstance(v, pd.Series) and not pd.api.types.is_numeric_dtype(v)]
        if text or categorical:
            if not (text and categorical):
                raise FormulaError("a categorical column may only be compared with one of its text values")
            if op not in (ast.Eq, ast.NotEq):
                raise FormulaError("a categorical column may only be compared with == or !=")
            s, t = (a, b) if isinstance(a, pd.Series) else (b, a)
            if t not in vocab.categories[s.name]:
                raise FormulaError(f"value '{t}' does not occur in column {s.name}; valid values: {vocab.categories[s.name]}")
            return (s == t) if op is ast.Eq else (s != t)
        if op not in _COMPARE:
            raise FormulaError(f"comparison not allowed: {op.__name__}")
        result = _COMPARE[op](_num(a), _num(b))
        if not isinstance(result, pd.Series):
            raise FormulaError("a comparison must involve a column")
        return result
    if isinstance(n, ast.Call):
        if not isinstance(n.func, ast.Name) or n.func.id not in FUNCTIONS:
            raise FormulaError(f"function not allowed; only {sorted(FUNCTIONS)}")
        if n.keywords:
            raise FormulaError("keyword arguments are not allowed")
        f, args = n.func.id, n.args
        if f == "mean":
            if len(args) < 2:
                raise FormulaError("mean() needs two or more arguments")
            values = [_num(_eval(a, df, ref, vocab, info)) for a in args]
            return pd.concat([v if isinstance(v, pd.Series) else pd.Series(v, index=df.index) for v in values], axis=1).mean(axis=1)
        if f == "group_median":
            if len(args) != 2 or not all(isinstance(a, ast.Name) for a in args):
                raise FormulaError("group_median(numeric_column, group_column): two column names")
            column, group = (_column(a.id, vocab, info) for a in args)
            if column not in vocab.numeric:
                raise FormulaError(f"the first argument of group_median must be numeric: {column}")
            if df[group].nunique() > MAX_GROUP_VALUES:
                raise FormulaError(f"group column {group} has more than {MAX_GROUP_VALUES} values")
            info["group_median"] = True
            return df[group].map(ref.groupby(group)[column].median()).astype(float)
        if len(args) != 3:
            raise FormulaError("if_else() needs three arguments: condition, a, b")
        condition = _bool(_eval(args[0], df, ref, vocab, info))
        x, y = _num(_eval(args[1], df, ref, vocab, info)), _num(_eval(args[2], df, ref, vocab, info))
        return pd.Series(np.where(condition, x, y), index=df.index).astype(float)
    raise FormulaError(f"form not allowed: {type(n).__name__}")


def evaluate_formula(formula, df: pd.DataFrame, vocab: FeatureVocabulary, ref: pd.DataFrame = None):
    """Rumus -> (Series float, keterangan). `ref` adalah data acuan group_median (lipatan latih saat evaluasi; bawaan `df`)."""
    if not isinstance(formula, str) or not formula.strip():
        raise FormulaError("empty formula")
    if len(formula) > MAX_FORMULA_LENGTH:
        raise FormulaError(f"formula longer than {MAX_FORMULA_LENGTH} characters")
    try:
        tree = ast.parse(formula, mode="eval")
    except SyntaxError as e:
        raise FormulaError(f"invalid syntax: {e.msg}") from None
    info = {"columns": set(), "group_median": False}
    v = _eval(tree.body, df, df if ref is None else ref, vocab, info)
    if not isinstance(v, pd.Series):
        raise FormulaError("a formula must use at least one column")
    return _num(v).astype(float), {"columns": sorted(info["columns"]), "group_median": info["group_median"], "shape": ast.dump(tree.body)}


def check_feature(name, formula, theory, reason, df: pd.DataFrame, vocab: FeatureVocabulary, others: dict):
    """Pemeriksa usulan, juga dipakai Validation. Mengembalikan (masalah [(aturan, pesan)], nilai | None, keterangan | None, kena_pagar)."""
    problems = []
    if not isinstance(name, str) or not NAME_PATTERN.match(name):
        problems.append(("name", "name must be lowercase letters, digits, underscores, 3 to 41 characters, starting with a letter"))
    elif name in df.columns or name in others:
        problems.append(("name", f"name '{name}' is already used (data column or another proposal); remove_proposal first or choose another name"))
    if not isinstance(theory, str) or len(theory.strip()) < 10:
        problems.append(("text", "theory needs at least 10 characters: name the theory or finding and its source (author, year) if known"))
    if not isinstance(reason, str) or len(reason.strip()) < 15:
        problems.append(("text", "reason needs at least 15 characters"))
    try:
        v, info = evaluate_formula(formula, df, vocab)
    except FormulaError as e:
        return problems + [("guardrail_column" if e.guardrail else "formula", str(e))], None, None, e.guardrail
    if not np.isfinite(v).all():
        problems.append(("non_finite", f"result is infinite on {int(np.isinf(v).sum())} rows and empty on {int(v.isna().sum())} rows "
                                       "(division by zero?); e.g. add + 1 to the denominator"))
        return problems, v, info, False
    if v.nunique() <= 1:
        return problems + [("constant", "result is the same for every row")], v, info, False
    for c in vocab.numeric:
        r = v.corr(df[c].astype(float))
        if pd.notna(r) and abs(r) > COPY_THRESHOLD:
            problems.append(("column_copy", f"nearly a copy of column {c} (|r| = {abs(r):.3f}); a feature must combine information, not copy one column"))
            break
    for other, (v2, info2) in others.items():
        r = v.corr(v2)
        if info2["shape"] == info["shape"] or (pd.notna(r) and abs(r) > COPY_THRESHOLD):
            problems.append(("duplicate_feature", f"same as or nearly the same as proposal '{other}'"))
            break
    return problems, v, info, False


def value_summary(v: pd.Series) -> dict:
    return {"mean": round(float(v.mean()), 4), "sd": round(float(v.std()), 4), "min": round(float(v.min()), 4), "max": round(float(v.max()), 4),
            "unique_values": int(v.nunique())}


class FeatureTools:
    def __init__(self, df: pd.DataFrame, vocab: FeatureVocabulary):
        self.df, self.vocab = df, vocab
        self.proposals, self.values = {}, {}
        self.rejections, self.guardrail_rejections = [], []
        self.dictionary_viewed, self.summary = False, None

    def view_column_dictionary(self):
        self.dictionary_viewed = True
        columns = [{"column": c, "meaning": self.vocab.meaning(c), "type": "numeric", "min": float(self.df[c].min()), "max": float(self.df[c].max())}
                   if c in self.vocab.numeric else {"column": c, "meaning": self.vocab.meaning(c), "type": "categorical", "values": self.vocab.categories[c]}
                   for c in self.vocab.columns]
        return {"columns": columns, "forbidden_columns": sorted(self.vocab.forbidden), "functions": FUNCTIONS,
                "operators": "+ - * / ( ), comparisons < <= > >= == != (one per expression), & | to combine conditions; "
                             "categorical columns are compared with text, e.g. OverTime == \"Yes\"",
                "feature_count": f"{MIN_FEATURES} to {MAX_FEATURES}", "rows": len(self.df)}

    def view_column_summary(self, column):
        if column in self.vocab.forbidden:
            self.guardrail_rejections.append({"tool": "view_column_summary", "column": column})
            return {"status": "rejected", "problems": [f"GUARDRAIL: forbidden column: {column}"]}
        if column not in self.vocab.columns:
            return {"status": "rejected", "problems": [f"unknown column: {column}"]}
        s = self.df[column]
        if column in self.vocab.numeric:
            return {"column": column, **{k: round(float(v), 3) for k, v in s.describe().items()}}
        return {"column": column, "frequency": {k: int(v) for k, v in s.value_counts().items()}}

    def propose_feature(self, name, formula, theory, reason):
        if not self.dictionary_viewed:
            return {"status": "rejected", "problems": ["call view_column_dictionary first"]}
        if len(self.proposals) >= MAX_FEATURES:
            return {"status": "rejected", "problems": [f"already {MAX_FEATURES} features (limit); remove_proposal first to replace one"]}
        problems, v, info, guardrail = check_feature(name, formula, theory, reason, self.df, self.vocab,
                                                     {n: (self.values[n], p["_info"]) for n, p in self.proposals.items()})
        if problems:
            self.rejections.append({"name": name, "formula": formula, "problems": problems})
            if guardrail:
                self.guardrail_rejections.append({"tool": "propose_feature", "formula": formula})
            return {"status": "rejected", "problems": [f"{rule}: {msg}" for rule, msg in problems]}
        self.proposals[name] = {"name": name, "formula": formula, "theory": theory.strip(), "reason": reason.strip(), "columns_used": info["columns"],
                                "uses_group_median": info["group_median"], "source_status": "unverified", "_info": info}
        self.values[name] = v
        return {"status": "accepted", "name": name, "summary": value_summary(v), "uses_group_median": info["group_median"],
                "proposal_count": len(self.proposals)}

    def list_proposals(self):
        return {"proposals": [{k: p[k] for k in ("name", "formula", "theory")} for p in self.proposals.values()],
                "count": len(self.proposals), "rejected": len(self.rejections)}

    def remove_proposal(self, name):
        if name not in self.proposals:
            return {"status": "rejected", "problems": [f"no proposal named {name}"]}
        del self.proposals[name], self.values[name]
        return {"status": "removed", "proposal_count": len(self.proposals)}

    def finish(self, summary):
        if len(self.proposals) < MIN_FEATURES:
            return {"status": "rejected", "problems": [f"only {len(self.proposals)} features; at least {MIN_FEATURES}"]}
        self.summary = str(summary)
        return {"status": "finished", "proposal_count": len(self.proposals)}

    def spec(self) -> list[dict]:
        return [{k: v for k, v in p.items() if not k.startswith("_")} for p in self.proposals.values()]


def feature_tools(t: FeatureTools) -> list[Tool]:
    return [
        Tool("view_column_dictionary", "Dictionary of usable columns (meaning, type, range or category values), forbidden columns, formula functions and operators.",
             {}, t.view_column_dictionary),
        Tool("view_column_summary", "Distribution of one column (descriptive statistics or frequencies). Contains no information about the label.",
             {"type": "object", "properties": {"column": _str("column name from the dictionary")}, "required": ["column"]}, t.view_column_summary),
        Tool("propose_feature",
             "Propose ONE feature. Code parses and computes the formula and returns its distribution, or rejects it (with a list of problems) when: "
             "the name is invalid or taken, a column is unknown or forbidden, a function/operator is not allowed, the result is infinite or empty, "
             "constant, nearly a copy of one column, nearly the same as another proposal, or theory/reason is too short. Fix and submit again.",
             {"type": "object", "properties": {
                 "name": _str("feature name: lowercase and underscores, e.g. career_stagnation"),
                 "formula": _str("formula in the restricted language, e.g. YearsSinceLastPromotion / (YearsAtCompany + 1)"),
                 "theory": _str("in Indonesian: the turnover theory or finding behind it, with source (author, year) if known; write 'sumber tidak pasti' if unsure"),
                 "reason": _str("in Indonesian, 1-2 sentences: why this feature is relevant to an employee's risk of leaving")},
              "required": ["name", "formula", "theory", "reason"]}, t.propose_feature),
        Tool("list_proposals", "Accepted proposals so far.", {}, t.list_proposals),
        Tool("remove_proposal", "Remove one accepted proposal.", {"type": "object", "properties": {"name": _str("proposal name")}, "required": ["name"]},
             t.remove_proposal),
        Tool("finish", f"End with a summary (rejected when there are fewer than {MIN_FEATURES} proposals).",
             {"type": "object", "properties": {"summary": _str("summary: proposed features, rejected ones, and their theoretical basis")},
              "required": ["summary"]}, t.finish),
    ]


FEATURE_SYSTEM = (
    "You are the domain-feature Enrichment Agent for HR Retention data. You do NOT compute anything: you choose tools and arguments; code parses formulas, computes them, and enforces guardrails.\n"
    "Rules:\n"
    f"- Propose {MIN_FEATURES} to {MAX_FEATURES} features that combine original columns into concepts from employee turnover theory or research findings (e.g. ratios, position relative to a group, composite scores, combined conditions).\n"
    "- You have no access to the leave/stay label and will not be given prediction results. Choose features for their theoretical basis, not for guessed results.\n"
    "- Use only columns from view_column_dictionary. Forbidden columns (label, age, gender, marital status, ID, enrichment columns) must not be used in any form.\n"
    "- Formulas use a restricted language: column names, numbers, + - * / and parentheses, one comparison per expression, & or | to combine conditions, and the functions mean(), group_median(), if_else(). Categorical columns are compared with their text values.\n"
    "- Avoid division by zero (some year columns are 0): add + 1 to the denominator when needed.\n"
    "- Do not propose a feature that only copies or scales one column.\n"
    "- theory and reason are written in Indonesian, because researchers and HR staff read them. Name the theory or finding and its source; never invent a source. Write 'sumber tidak pasti' if unsure.\n"
    "- You may call several tools at once. When a proposal is rejected, read the problems, fix them, and submit again. Do not resubmit the same proposal unchanged.\n"
    "- End with finish(summary).")


def feature_goal(rows: int) -> str:
    return (f"Propose {MIN_FEATURES} to {MAX_FEATURES} domain features that help a model predict employee attrition risk in the Retention data ({rows} employees). "
            "Order of work: view_column_dictionary once; view_column_summary when needed; propose_feature one feature at a time; when enough, call finish.")


def run_feature_agent(name, df: pd.DataFrame, client, out_dir, max_steps=25, tool_limit=6, correction: str | None = None):
    """Mengembalikan (alat, meta); `df` boleh memuat `Attrition`, tetapi alat tidak pernah membacanya. `correction`: catatan koreksi
    manusia dari HC1 putaran sebelumnya, ditambahkan ke tujuan agen."""
    t = FeatureTools(df, build_vocabulary(df))
    goal = feature_goal(len(df)) + ("\n\n" + correction if correction else "")
    meta = run_agent_loop(name=name, client=client, tools=feature_tools(t), system=FEATURE_SYSTEM, goal=goal,
                          is_done=lambda: t.summary is not None, out_dir=out_dir, max_steps=max_steps, tool_limit=tool_limit, history_window=40)
    return t, meta


# Enrichment Agent, fase fitur domain
def run_agent(name, df: pd.DataFrame, client, out_dir, correction: str | None = None) -> dict:
    """Fase fitur domain untuk seluruh data (satu loop). Hasilnya disimpan (`features_<name>.json`), jadi putaran yang terputus
    dilanjutkan tanpa memanggil model lagi. Mengembalikan {spec, rejected, guardrail_rejections, summary, meta}."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"features_{name}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    t, meta = run_feature_agent(f"{name}_features", df, client, out, correction=correction)
    features = {"spec": t.spec(), "rejected": len(t.rejections), "guardrail_rejections": len(t.guardrail_rejections), "summary": t.summary,
                "meta": meta}
    f.write_text(json.dumps(features, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return features


def approved_spec(spec: list[dict], decisions: dict) -> list[dict]:
    """Hanya usulan yang disetujui manusia di HC1; `decisions` = {nama: rujukan keputusan, mis. "HC1-003 approve"}."""
    unknown = sorted(set(decisions) - {p["name"] for p in spec})
    if unknown:
        raise ValueError(f"decisions for unknown features: {unknown}")
    return [{**p, "hc1_decision": decisions[p["name"]]} for p in spec if p["name"] in decisions]


def compute_features(spec: list[dict], df: pd.DataFrame, vocab: FeatureVocabulary, ref: pd.DataFrame = None) -> pd.DataFrame:
    """Nilai fitur untuk `df`; group_median dihitung dari `ref` (lipatan latih) agar tidak bocor dari data uji."""
    return pd.DataFrame({p["name"]: evaluate_formula(p["formula"], df, vocab, ref)[0] for p in spec}, index=df.index)
