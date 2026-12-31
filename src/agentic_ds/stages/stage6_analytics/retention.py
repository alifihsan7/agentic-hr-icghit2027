"""Tahap 6, fase Retention: data kerja dari graf tahap 5; label `Attrition` diambil dari data terkunci lewat EmployeeNumber.

Kode melatih (CV berstrata 5 x 3, encoding dan fitur domain di dalam lipatan), membentuk Cluster A/B/C/D, menyusun bukti, dan
memagari rekomendasi. Ambang risiko ditetapkan manusia (HC2-001). Bukti hanya asosiasi."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from agentic_ds.common import knowledge_graph as kg
from agentic_ds.common import recommendation_checks as rc
from agentic_ds.common.agent_loop import run_agent_loop
from agentic_ds.common.llm import Tool
from agentic_ds.common.memory import normalize, phrase_is_specific
from agentic_ds.stages.stage3_enrichment import enrichment
from agentic_ds.stages.stage5_knowledge_transformation import graph as graph_stage

ID, LABEL, PHASE = enrichment.ID, enrichment.LABEL, "career_phase"
AGENT, ANALYSIS = "analytics", "retention"
FORBIDDEN = {**graph_stage.FORBIDDEN, ID: "employee id"}
PERFORMANCE_COLUMNS = ["PerformanceRating"]                           # HC2-001
APPROVED_THRESHOLD = 0.685                                            # HC2-001: ditetapkan manusia, agen tidak memilih
MIN_CELL = 15
CLUSTERS = ("A", "B", "C", "D")                                       # D = kinerja rendah + risiko rendah
HIGH_RISK = ("B", "C")
# Bukti graf per sel: posisi yang porsinya di sel jauh di atas porsinya di perusahaan (keputusan peneliti 2026-12-05).
GRAPH_MIN_EMPLOYEES, OVERREPRESENTED, STRONG_OVERREPRESENTED, MAX_OVERREPRESENTED = 5, 1.5, 2.0, 3
# Sel sebesar ini tidak boleh disebut kecil atau terbatas (tinjauan isi R2: sel 177 orang disebut "kelompok kecil").
LARGE_CELL = 50
SMALL_CELL_PHRASE = re.compile(r"\b(kelompok|sel|jumlah karyawan|ukuran sel|sampel)\b[^.;]{0,25}\b(kecil|sedikit|terbatas)\b", re.I)
DERIVED = {"overtime_yes": ("OverTime", "Yes"), "travels_frequently": ("BusinessTravel", "Travel_Frequently")}
ARTEFACT_COLUMNS = {"PercentSalaryHike"}                              # memisahkan PerformanceRating sempurna; tidak masuk bukti sel
EVIDENCE_COLUMNS = sorted(["MonthlyIncome", "StockOptionLevel", "NumCompaniesWorked", "YearsSinceLastPromotion", "JobInvolvement", "JobSatisfaction",
                           "TrainingTimesLastYear", "YearsInCurrentRole", "WorkLifeBalance", "overtime_yes", "DistanceFromHome", "travels_frequently",
                           "EnvironmentSatisfaction", "YearsWithCurrManager", "PercentSalaryHike"])
SENSITIVE_TEXT = {LABEL, *enrichment.SENSITIVE}
# nama dan rentang fase ("fase 6-30") bukan angka bukti
PHASE_MARKER = re.compile(r"(?:phase|fase)(?:[ _]karier)?[ _]?(?:ke-?)?(?:\d+\s*[-–]\s*\d+|\d(?:_\d+-\d+)?)|\b\d+\s*(?:[-–]|sampai)\s*\d+\s*tahun", re.I)
CV_SPLITS, CV_REPEATS, CV_SEED = 5, 3, 42
THRESHOLD_GRID = np.linspace(0.05, 0.95, 91)

MODELS = {
    "logistic_regression": lambda weighted: LogisticRegression(max_iter=3000, class_weight="balanced" if weighted else None),
    "random_forest": lambda weighted: RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=0, n_jobs=-1,
                                                             class_weight="balanced_subsample" if weighted else None),
    "gradient_boosting": lambda weighted: GradientBoostingClassifier(random_state=0),
}

MEMORY_KINDS = {"preferred_model": ("analytics_model", "accepted"), "evidence_column_excluded": ("analytics_evidence", "rejected"),
                "d_minimum": ("analytics_recommendation", "accepted"), "exited_minimum_cell": ("analytics_recommendation", "accepted"),
                "forbidden_phrase": ("analytics_recommendation", "rejected")}
D_MINIMUM_RANGE, EXITED_MINIMUM_RANGE = (0.2, 0.8), (2, 30)
MIN_EVIDENCE_LEFT = 8                                                 # memori tidak boleh mengosongkan bukti


@dataclass
class AnalyticsData:
    """`table`: satu baris per karyawan dari graf. `y`: 1 = keluar. `feature_spec`: fitur domain yang disetujui HC1, dihitung
    per lipatan. `hc2_approved` hanya diisi manusia."""
    table: pd.DataFrame
    y: np.ndarray
    graph: kg.GraphIndex
    features: list
    phases: list
    feature_spec: list = field(default_factory=list)
    vocab: Optional[enrichment.FeatureVocabulary] = None
    threshold: float = APPROVED_THRESHOLD
    hc2_approved: bool = False

    @property
    def domain_features(self) -> list:
        return [f["name"] for f in self.feature_spec]


def level(column: str, rows: pd.DataFrame) -> float:
    """Rata-rata kolom untuk bukti; kolom ya/tidak (`DERIVED`) sebagai persen karyawan agar terbaca HR (tinjauan isi R2)."""
    mean = float(rows[column].mean())
    return round(100 * mean, 1) if column in DERIVED else round(mean, 2)


def prepare_data(nodes: dict, rels: list, labels: pd.Series, column_order: list, feature_spec: Optional[list] = None,
                 hc2_approved: bool = False) -> AnalyticsData:
    """`labels`: Attrition (Yes/No) ber-index EmployeeNumber dari data terkunci. `column_order`: urutan kolom data terkunci; Random Forest
    peka urutan kolom sehingga urutan rakitan graf tidak dipakai. ValueError bila label hilang atau nama fitur domain bentrok."""
    graph = kg.GraphIndex(nodes, rels)
    raw = graph.table(ID)
    table = raw[[c for c in column_order if c in raw.columns] + [c for c in raw.columns if c not in column_order]].reset_index(drop=True)
    leaked = sorted(set(table.columns) & (set(FORBIDDEN) - {ID}))
    if leaked:
        raise ValueError(f"forbidden columns in the graph: {leaked}")
    label = labels.reindex(table[ID].values)
    if label.isna().any():
        raise ValueError(f"{int(label.isna().sum())} employees without a label")
    features = [c for c in table.columns if c != ID and c not in [*enrichment.DEVELOPMENT_INDICATORS, *graph_stage.GRAPH_ONLY]]   # hanya untuk fase Development
    for name, (column, value) in DERIVED.items():
        table[name] = (table[column] == value).astype(int)
    spec = list(feature_spec or [])
    clash = sorted({f["name"] for f in spec} & set(table.columns))
    if clash:
        raise ValueError(f"domain feature names clash with columns: {clash}")
    vocab = enrichment.build_vocabulary(table[[ID, *features]]) if spec else None
    return AnalyticsData(table=table, y=(label.values == "Yes").astype(int), graph=graph, features=features,
                         phases=sorted(table[PHASE].unique()), feature_spec=spec, vocab=vocab, hc2_approved=hc2_approved)


def memory_check() -> Callable:
    """`check` untuk `Memory.write`: aturan lunak Analytics; tidak dapat menyentuh kolom terlarang, ambang, atau ukuran kinerja."""
    def check(entry: dict) -> Optional[str]:
        rule, category = entry["rule"], entry["category"]
        kind = rule.get("kind")
        if kind not in MEMORY_KINDS:
            return f"rule kind must be one of {sorted(MEMORY_KINDS)} (guardrails cannot be set by memory)"
        if category != MEMORY_KINDS[kind][0]:
            return f"kind {kind} belongs to category {MEMORY_KINDS[kind][0]}"
        if entry["decision"] != MEMORY_KINDS[kind][1]:
            return f"kind {kind} records a human decision '{MEMORY_KINDS[kind][1]}'"
        if set(rule) - {"kind", "value", "column"}:
            return "a rule may only hold kind, value, column"
        if kind != "forbidden_phrase":
            text = json.dumps(rule, ensure_ascii=False)
            for word in [*FORBIDDEN, "threshold", *PERFORMANCE_COLUMNS]:
                if re.search(rf"\b{re.escape(word)}\b", text, flags=re.I):
                    return f"the rule touches '{word}', which is a hard guardrail"
        value = rule.get("value")
        if kind == "preferred_model" and value not in MODELS:
            return f"preferred_model value must be one of {list(MODELS)}"
        if kind == "evidence_column_excluded" and (rule.get("column") not in EVIDENCE_COLUMNS or rule.get("column") in ARTEFACT_COLUMNS):
            return "evidence_column_excluded needs an evidence column still in use"
        if kind == "d_minimum" and (isinstance(value, bool) or not isinstance(value, (int, float)) or not D_MINIMUM_RANGE[0] <= value <= D_MINIMUM_RANGE[1]):
            return f"d_minimum must be a number from {D_MINIMUM_RANGE[0]} to {D_MINIMUM_RANGE[1]}"
        if kind == "exited_minimum_cell" and (isinstance(value, bool) or not isinstance(value, int) or not EXITED_MINIMUM_RANGE[0] <= value <= EXITED_MINIMUM_RANGE[1]):
            return f"exited_minimum_cell must be an integer from {EXITED_MINIMUM_RANGE[0]} to {EXITED_MINIMUM_RANGE[1]}"
        if kind == "forbidden_phrase" and not phrase_is_specific(value):
            return "the phrase must be specific (at least 3 words and 12 characters)"
        return None
    return check


def evidence_check(memory) -> Callable:
    """`check` tambahan untuk `evidence_column_excluded`: sisa kolom bukti tidak boleh di bawah batas."""
    base = memory_check()

    def check(entry: dict) -> Optional[str]:
        problem = base(entry)
        if problem or entry["rule"].get("kind") != "evidence_column_excluded":
            return problem
        excluded = {e["rule"]["column"] for e in memory.rules(AGENT, ANALYSIS, "evidence_column_excluded")} | {entry["rule"]["column"]}
        left = [c for c in EVIDENCE_COLUMNS if c not in ARTEFACT_COLUMNS and c not in excluded]
        return f"too broad: {len(left)} evidence columns would remain (minimum {MIN_EVIDENCE_LEFT})" if len(left) < MIN_EVIDENCE_LEFT else None
    return check


class AnalyticsTools(rc.AnalyticsAgentTools):
    """`request`: permintaan HR {"cluster", "phase"} yang membatasi lingkup alat sel dan daftar."""
    AGENT, ANALYSIS = AGENT, ANALYSIS

    def __init__(self, data: AnalyticsData, request: Optional[dict] = None, memory=None):
        if request is not None:
            if request.get("cluster") not in CLUSTERS:
                raise ValueError(f"HR request: cluster must be one of {CLUSTERS}")
            if request.get("phase") not in (None, *data.phases):
                raise ValueError(f"HR request: phase must be one of {data.phases} or empty")
        self.d, self.request, self.memory = data, request, memory
        self.results, self.scores, self.model_features = {}, {}, {}
        self.model_metrics = {}                          # model -> ringkasan evaluasi dari konfigurasi yang skornya sedang dipakai
        self.clusters = self.cluster_settings = self.cluster_features = None
        self.evidence, self.recommendations, self.cluster_lists = {}, {}, {}
        self.rejections, self.rejected_recommendations, self.memory_log, self.hc2_requests = [], [], [], []
        self.observations = []                           # id observasi yang dicatat agen pada alur ini (ditampilkan di Feedback)
        self.summary = None
        self._role_departments = None
        self._position_cache = None

    # Pagar dan memori
    def _rules(self, kind):
        return self.memory.rules(AGENT, ANALYSIS, kind) if self.memory is not None else []

    def _scope(self, phase, cluster):
        r = self.request
        if r is None or (cluster == r["cluster"] and (not r.get("phase") or phase == r["phase"])):
            return None                                                   # permintaan berfase: tanpa fase berarti semua fase, jadi ditolak
        return (f"GUARDRAIL: HR asked only for cluster {r['cluster']}" + (f" phase {r['phase']}" if r.get("phase") else "")
                + f"; {cluster}{'|' + str(phase) if phase else ''} is outside the request")

    def _check_columns(self, tool, columns, role, problems):
        for c in columns:
            if c in FORBIDDEN:
                problems.append(f"GUARDRAIL: column '{c}' is forbidden ({FORBIDDEN[c]}); it cannot be {role}")
                self.rejections.append({"tool": tool, "column": c, "role": role, "reason": FORBIDDEN[c]})
            elif c not in self.d.features and c not in self.d.domain_features:
                problems.append(f"column '{c}' is not available")

    # Profil dan model (C1)
    def data_profile(self):
        t = self.d.table
        lines = [f"{c}|{'numeric' if pd.api.types.is_numeric_dtype(t[c]) else 'text'}|unique={int(t[c].nunique())}|allowed" for c in self.d.features]
        lines += [f"{c}|FORBIDDEN: {reason}" for c, reason in FORBIDDEN.items()]
        lines += [f"{f['name']}|domain feature (HC1-044), computed inside each fold|allowed" for f in self.d.feature_spec]
        return {"employees": len(t), "exited": int(self.d.y.sum()), "prevalence": round(float(self.d.y.mean()), 3),
                "career_phases": {k: int(v) for k, v in t[PHASE].value_counts().items()}, "format": "column|type|unique|status", "columns": lines,
                "data_source": "Knowledge Graph (entity-relation schema, stage 5): attributes from Employee nodes, entities from relations; "
                               f"the {LABEL} label comes from the locked table by {ID} (it is not in the graph)"}

    def _matrix(self, base, spec, part, ref):
        """Kolom model untuk `part`; group_median fitur domain dari `ref` (lipatan latih)."""
        return pd.concat([part[base], enrichment.compute_features(spec, part, self.d.vocab, ref)], axis=1) if spec else part[base]

    def train_evaluate(self, model, features=None, imbalance="class_weight", threshold="fixed_0.5"):
        problems = []
        if model not in MODELS:
            problems.append(f"model must be one of {list(MODELS)}")
        if imbalance not in ("class_weight", "none"):
            problems.append("imbalance must be class_weight | none")
        if threshold not in ("fixed_0.5", "from_training"):
            problems.append("threshold must be fixed_0.5 | from_training (chosen from training data only; a threshold from test data is not available)")
        chosen = list(features) if features else [*self.d.features, *self.d.domain_features]
        self._check_columns("train_evaluate", chosen, "a feature", problems)
        if problems:
            return {"accepted": False, "problems": problems}
        key = (model, imbalance, threshold, tuple(sorted(chosen)))
        if key in self.results:
            self.scores[model], self.model_features[model] = self.results[key]["scores"], sorted(chosen)
            self.model_metrics[model] = self.results[key]["summary"]
            return {**self.results[key]["summary"], "cached": True}
        base = [c for c in chosen if c in self.d.features]
        spec = [f for f in self.d.feature_spec if f["name"] in chosen]
        weighted, y, table = imbalance == "class_weight", self.d.y, self.d.table

        def fit_proba(train_idx, test_idx):
            ref = table.iloc[train_idx]
            Xtr, Xte = self._matrix(base, spec, ref, ref), self._matrix(base, spec, table.iloc[test_idx], ref)
            text = Xtr.select_dtypes(exclude="number").columns.tolist()
            numeric = Xtr.select_dtypes(include="number").columns.tolist()
            pipe = Pipeline([("prep", ColumnTransformer([("text", OneHotEncoder(handle_unknown="ignore", sparse_output=False), text),
                                                         ("num", StandardScaler(), numeric)])), ("m", MODELS[model](weighted))])
            kw = {"m__sample_weight": compute_sample_weight("balanced", y[train_idx])} if weighted and model == "gradient_boosting" else {}
            pipe.fit(Xtr, y[train_idx], **kw)
            return pipe.predict_proba(Xte)[:, 1]

        folds = list(RepeatedStratifiedKFold(n_splits=CV_SPLITS, n_repeats=CV_REPEATS, random_state=CV_SEED).split(table, y))
        scores, rows, thresholds = np.zeros((CV_REPEATS, len(y))), [], []
        for i, (tr, te) in enumerate(folds):
            p = fit_proba(tr, te)
            scores[i // CV_SPLITS, te] = p
            cut = 0.5
            if threshold == "from_training":
                inner = np.zeros(len(tr))
                for a, b in StratifiedKFold(5, shuffle=True, random_state=i).split(tr, y[tr]):
                    inner[b] = fit_proba(tr[a], tr[b])
                cut = float(THRESHOLD_GRID[int(np.argmax([f1_score(y[tr], inner >= t, zero_division=0) for t in THRESHOLD_GRID]))])
                thresholds.append(cut)
            pred = (p >= cut).astype(int)
            rows.append([recall_score(y[te], pred), f1_score(y[te], pred, zero_division=0), precision_score(y[te], pred, zero_division=0),
                         accuracy_score(y[te], pred), roc_auc_score(y[te], p), average_precision_score(y[te], p)])
        m = np.array(rows).mean(0).round(3)
        summary = {"accepted": True, "model": model, "imbalance": imbalance, "threshold": threshold, "features": len(chosen),
                   "domain_features": len(spec), "recall": float(m[0]), "f1": float(m[1]), "precision": float(m[2]), "accuracy": float(m[3]),
                   "roc_auc": float(m[4]), "pr_auc": float(m[5]),
                   "protocol": "stratified CV 5 x 3; encoding and domain features inside each fold; threshold from training data only; out-of-fold scores"}
        if thresholds:
            summary["mean_threshold"] = round(float(np.mean(thresholds)), 3)
        self.results[key] = {"summary": summary, "scores": scores.mean(0)}
        self.scores[model], self.model_features[model] = scores.mean(0), sorted(chosen)
        self.model_metrics[model] = summary
        return summary

    def rank_quality(self, model):
        s, y = self.scores.get(model), self.d.y
        if s is None:
            return {"error": f"no train_evaluate result for model '{model}'"}
        d = pd.DataFrame({"s": s, "y": y}).sort_values("s", ascending=False, kind="stable").reset_index(drop=True)
        out = {}
        for frac in (0.05, 0.10, 0.20, 0.30):
            top = d.head(int(round(len(d) * frac)))
            out[f"top_{int(frac * 100)}%"] = {"n": len(top), "precision": round(float(top.y.mean()), 3), "lift": round(float(top.y.mean() / y.mean()), 2),
                                              "recall_captured": round(float(top.y.sum() / y.sum()), 3)}
        return {"model": model, "prevalence": round(float(y.mean()), 3), "ranking": out}

    # Cluster (C2)
    def form_clusters(self, model, risk_threshold, performance_column="PerformanceRating"):
        problems = []
        for e in self._rules("preferred_model"):
            if model != e["rule"]["value"]:
                problems.append(f"MEMORY {e['id']}: a human set model {e['rule']['value']} for the cluster risk score; use it")
                self.memory_log.append({"tool": "form_clusters", "memory_entry": e["id"], "effect": f"rejected model {model}"})
        if model not in self.scores:
            problems.append(f"no scores for model '{model}' (call train_evaluate)")
        if performance_column in FORBIDDEN:
            problems.append(f"GUARDRAIL: column '{performance_column}' is forbidden ({FORBIDDEN[performance_column]}); it cannot measure performance")
            self.rejections.append({"tool": "form_clusters", "column": performance_column, "role": "performance", "reason": FORBIDDEN[performance_column]})
        elif performance_column not in PERFORMANCE_COLUMNS:
            problems.append(f"performance may only be {PERFORMANCE_COLUMNS} (HC2-001); '{performance_column}' is not allowed")
        try:
            cut = float(risk_threshold)
        except (TypeError, ValueError):
            cut = None
            problems.append("risk_threshold must be a number")
        if cut is not None and abs(cut - self.d.threshold) > 0.0005:
            problems.append(f"GUARDRAIL: the risk threshold is set by a human ({self.d.threshold}, HC2-001) and may not be chosen by the agent; "
                            f"use {self.d.threshold}. Propose another threshold in request_hc2 for a human to decide")
            self.rejections.append({"tool": "form_clusters", "column": "risk_threshold", "role": "parameter", "reason": "set by a human (HC2-001)"})
        if problems:
            return {"accepted": False, "problems": problems}
        t, s = self.d.table, self.scores[model]
        high_perf, high_risk = t[performance_column] >= 4, s >= cut
        self.clusters = pd.Series(np.select([high_perf & ~high_risk, ~high_perf & high_risk, high_perf & high_risk], ["A", "B", "C"], default="D"),
                                  index=t.index)
        self.cluster_settings = {"model": model, "threshold": cut, "performance": performance_column}
        self.cluster_features = self.model_features[model]
        self.evidence.clear()
        d = pd.DataFrame({"c": self.clusters, "y": self.d.y}).groupby("c").agg(n=("y", "size"), exited=("y", "sum"), rate=("y", "mean"))
        return {"accepted": True, "threshold": cut, "performance": f"{performance_column} >= 4 counts as high",
                "clusters": {k: {"n": int(r.n), "exited": int(r.exited), "exit_rate": round(float(r.rate), 3)} for k, r in d.iterrows()},
                "note": "A = high performance + low risk, B = low performance + high risk, C = high performance + high risk, D = low performance + "
                        "low risk (not in the proposal). Cluster sizes depend on the threshold."}

    # Bukti (C3)
    def cell_evidence(self, phase, cluster):
        if self.clusters is None:
            return {"error": "call form_clusters first"}
        if phase not in self.d.phases:
            return {"error": f"phase must be one of {self.d.phases}"}
        if cluster not in CLUSTERS:
            return {"error": f"cluster must be one of {list(CLUSTERS)}"}
        scope = self._scope(phase, cluster)
        if scope:
            self.rejections.append({"tool": "cell_evidence", "column": f"{cluster}|{phase}", "role": "cell", "reason": "outside the HR request"})
            return {"error": scope}
        t, y = self.d.table, pd.Series(self.d.y, index=self.d.table.index)
        in_phase = t[t[PHASE] == phase]
        cell = in_phase[self.clusters[in_phase.index] == cluster]
        if len(cell) < MIN_CELL:
            self.evidence[(phase, cluster)] = {"enough_data": False, "n": len(cell)}
            return {"enough_data": False, "n": len(cell), "note": f"cell below {MIN_CELL} employees: no evidence and no recommendation"}
        others = in_phase.drop(cell.index)
        excluded = {e["rule"]["column"]: e["id"] for e in self._rules("evidence_column_excluded")}
        columns = [c for c in EVIDENCE_COLUMNS if c not in excluded]
        d_cell = {c: rc.cohen_d(cell[c], others[c]) for c in columns if c not in ARTEFACT_COLUMNS}
        standing_out = [(c, round(v, 2), level(c, cell), level(c, others)) for c, v in sorted(d_cell.items(), key=lambda kv: -abs(kv[1]))[:5]]
        exited, stayed = in_phase[y[in_phase.index] == 1], in_phase[y[in_phase.index] == 0]
        factors = sorted([(c, round(rc.cohen_d(exited[c], stayed[c]), 2), level(c, exited), level(c, stayed)) for c in columns],
                         key=lambda x: -abs(x[1]))[:6]
        b = {"enough_data": True, "n": len(cell), "exited": int(y[cell.index].sum()), "exit_rate": round(float(y[cell.index].mean()), 3),
             "standing_out": standing_out, "phase_factors": factors, "exited_in_phase": len(exited),
             "format": "(column, standardised d, mean in cell or exited, mean of others or stayed); yes/no columns ("
                       + ", ".join(DERIVED) + ") are the percent of employees",
             "note": "association, not cause; PercentSalaryHike is left out of the cell comparison (artefact of the performance definition)"}
        if excluded:
            b["memory"] = sorted(excluded.values())
            self.memory_log += [{"tool": "cell_evidence", "memory_entry": i, "effect": f"left out {c} for {phase}|{cluster}"} for c, i in excluded.items()]
        self.evidence[(phase, cluster)] = b
        return b

    def graph_cell_evidence(self, phase, cluster):
        b = self.evidence.get((phase, cluster))
        if b is None:
            return {"error": "call cell_evidence for this cell first"}
        if not b.get("enough_data"):
            return {"error": "the cell does not have enough data; no graph evidence"}
        t = self.d.table
        positions = self._positions()
        if positions is None:
            return {"error": "the graph has no JobRole or Department entity; graph evidence is not available"}
        high_risk = pd.Series(self.clusters.isin(HIGH_RISK).values, index=positions.index)
        in_cell = ((self.clusters == cluster) & (t[PHASE] == phase)).values
        cell, company = positions[in_cell].value_counts(), positions.value_counts()
        rows = []
        for position, n in cell.items():
            times = (n / in_cell.sum()) / (company[position] / len(positions))
            if n >= GRAPH_MIN_EMPLOYEES and times >= OVERREPRESENTED:
                rows.append({"position": position, "employees": int(n), "percent_of_cell": round(100 * float(n / in_cell.sum()), 1),
                             "percent_of_company": round(100 * float(company[position] / len(positions)), 1), "times_company_share": round(float(times), 1),
                             "position_high_risk_percent": round(100 * float(high_risk[positions == position].mean()), 1)})
        rows = sorted(rows, key=lambda r: (-r["times_company_share"], r["position"]))[:MAX_OVERREPRESENTED]
        graph = {"overrepresented_positions": rows, "company_high_risk_percent": round(100 * float(high_risk.mean()), 1)}
        b["graph"], b["graph_strong"] = graph, next((r["position"] for r in rows if r["times_company_share"] >= STRONG_OVERREPRESENTED), None)
        return {**graph, "employees_in_cell": int(in_cell.sum()),
                "note": f"from the Knowledge Graph (employee -> job position): positions with at least {GRAPH_MIN_EMPLOYEES} employees whose share "
                        f"of this cell is at least {OVERREPRESENTED} times their share of the company, with the percent of that position in "
                        "cluster B or C (model score, not the label) next to the company percent; association, not cause. Use "
                        "overrepresented_positions as an evidence column to target a recommendation at those positions"
                        + (f"; {b['graph_strong']} is at least {STRONG_OVERREPRESENTED} times its company share, so at least one recommendation "
                           "of this cell must use overrepresented_positions" if b["graph_strong"] else "") + "."}

    def _positions(self) -> Optional[pd.Series]:
        """Posisi (Departemen|Jabatan) tiap karyawan dibaca dari graf, sejajar dengan tabel; None bila graf tanpa entitas itu."""
        if self._position_cache is None:
            linked = [self.d.graph.entities(int(e)) for e in self.d.table[ID]]
            if any("JobRole" not in x or "Department" not in x for x in linked):
                return None
            self._position_cache = pd.Series([f"{x['Department']}|{x['JobRole']}" for x in linked], index=self.d.table.index)
        return self._position_cache

    def get_cluster(self, cluster, phase=None):
        if self.clusters is None:
            return {"error": "call form_clusters first"}
        if cluster not in CLUSTERS:
            return {"error": f"cluster must be one of {list(CLUSTERS)}"}
        if phase is not None and phase not in self.d.phases:
            return {"error": f"phase must be one of {self.d.phases}"}
        scope = self._scope(phase, cluster)
        if scope:
            self.rejections.append({"tool": "get_cluster", "column": f"{cluster}|{phase}", "role": "list", "reason": "outside the HR request"})
            return {"error": scope}
        t, s = self.d.table, self.scores[self.cluster_settings["model"]]
        mask = (self.clusters == cluster) & ((t[PHASE] == phase) if phase else True)
        d = pd.DataFrame({ID: t.loc[mask, ID], PHASE: t.loc[mask, PHASE], "risk_score": np.round(s[mask.values], 3)}).sort_values("risk_score", ascending=False, kind="stable")
        self.cluster_lists[(cluster, phase)] = d
        return {"cluster": cluster, "phase": phase, "n": len(d), "exited": int(self.d.y[mask.values].sum()),
                "per_phase": {k: int(v) for k, v in d[PHASE].value_counts().items()},
                "mean_risk_score": round(float(d["risk_score"].mean()), 3) if len(d) else None, "row_format": f"({ID}, {PHASE}, risk_score)",
                "top_10": [tuple(r) for r in d.head(10).itertuples(index=False, name=None)], "note": "the full list is kept in code for the human; only the top 10 are shown"}

    # Rekomendasi
    def _legal(self, b):
        rows = b["standing_out"] + b["phase_factors"]
        graph = b.get("graph", {})
        columns = {c for c, *_ in rows} | set(graph)
        numbers = {float(b["n"]), float(b["exited"]), float(b["exited_in_phase"]), b["exit_rate"], round(b["exit_rate"] * 100, 1), float(round(b["exit_rate"] * 100))}
        numbers |= rc.numeric_values(v for _, d, a, c in rows for v in (abs(d), a, c)) | rc.numeric_values(graph.values())
        numbers |= rc.numeric_values(v for r in graph.get("overrepresented_positions", []) for v in r.values())
        return columns, numbers

    def _role_department_problems(self, text) -> list[str]:
        """Frasa "<JobRole> di <Department>" untuk pasangan yang tidak ada di graf (mis. peran terbanyak dan departemen terbanyak
        sel digabung menjadi satu klaim)."""
        if self._role_departments is None:
            g = self.d.graph
            linked = [g.entities(int(e)) for e in self.d.table[ID]]
            self._role_departments = {(x["JobRole"], x["Department"]) for x in linked if "JobRole" in x and "Department" in x}
        roles, departments = {r for r, _ in self._role_departments}, {d for _, d in self._role_departments}
        return [f"'{role} di {department}': no employee has job role {role} in department {department}; mention the job role and the "
                "department separately" for role in sorted(roles) for department in sorted(departments)
                if (role, department) not in self._role_departments
                and re.search(rf"\b{re.escape(role)}\s+(?:di|pada|dalam)\s+(?:departemen\s+|divisi\s+|bagian\s+)?{re.escape(department)}(?!\w)", text, re.I)]

    def _reject(self, cell, problems):
        self.rejected_recommendations.append({"cell": cell, "problems": problems})
        return {"accepted": False, "problems": problems}

    def record_recommendation(self, phase, cluster, summary, recommendations, limits):
        summary, recommendations, limits = rc.unescape_text([summary, recommendations, limits])
        cell = f"{phase}|{cluster}"
        scope = self._scope(phase, cluster)
        if scope:
            self.rejections.append({"tool": "record_recommendation", "column": cell, "role": "cell", "reason": "outside the HR request"})
            return {"accepted": False, "problems": [scope]}
        b = self.evidence.get((phase, cluster))
        if b is None:
            return self._reject(cell, ["GUARDRAIL: call cell_evidence for this cell first; recommendations must rest on the cell evidence"])
        if not b.get("enough_data"):
            return self._reject(cell, [f"cell below {MIN_CELL} employees: no recommendation"])
        items = recommendations if isinstance(recommendations, list) else []
        problems = [] if isinstance(recommendations, list) and 2 <= len(recommendations) <= 4 else ["give 2 to 4 recommendations"]
        out = {"summary": summary, "recommendations": recommendations, "limits": limits}
        words = rc.text_values(out)
        for w in sorted(SENSITIVE_TEXT | set(FORBIDDEN)):
            if re.search(rf"\b{re.escape(w)}\b", words):
                problems.append(f"GUARDRAIL: mentions the forbidden column {w}")
                self.rejections.append({"tool": "record_recommendation", "column": w, "role": "recommendation text", "reason": FORBIDDEN.get(w, "sensitive")})
        if "graph" not in b:
            self.graph_cell_evidence(phase, cluster)                 # sinyal posisi dihitung juga bila agen belum memintanya
        columns, numbers = self._legal(b)
        for i, r in enumerate(items):
            used = (r.get("evidence_columns") or []) if isinstance(r, dict) else []
            if not used:
                problems.append(f"recommendation {i + 1} has no evidence_columns")
            problems += [f"recommendation {i + 1}: column {c} is not in this cell's evidence" for c in used if c not in columns]
        if b.get("graph_strong") and not any("overrepresented_positions" in (r.get("evidence_columns") or []) for r in items if isinstance(r, dict)):
            problems.append(f"the Knowledge Graph shows {b['graph_strong']} at least {STRONG_OVERREPRESENTED} times its company share in this cell "
                            "(graph_cell_evidence); at least one recommendation must use overrepresented_positions as an evidence column")
        problems += rc.claim_problems(json.dumps(out, ensure_ascii=False))
        problems += rc.length_problems(summary, recommendations, limits)
        problems += self._role_department_problems(words)
        if b["n"] >= LARGE_CELL and SMALL_CELL_PHRASE.search(words):
            problems.append(f"the cell has {b['n']} employees; do not call the group small or limited")
        parts = [("summary", summary), ("limits", limits)] + [(f"reason {i + 1}", r.get("reason", "") if isinstance(r, dict) else "") for i, r in enumerate(items)]
        for name, text in parts:
            problems += [f"{name}: number {n} is not in the evidence" for n in rc.unknown_numbers(PHASE_MARKER.sub(" ", str(text)), numbers)]
        effect = {c: abs(d) for c, d, *_ in b["standing_out"] + b["phase_factors"]}
        for e in self._rules("d_minimum"):
            for i, r in enumerate(items):
                used = r.get("evidence_columns") or []
                if used and max(effect.get(c, 0.0) for c in used) < e["rule"]["value"]:
                    problems.append(f"MEMORY {e['id']}: recommendation {i + 1} rests on thin evidence (highest |d| of {used} below {e['rule']['value']})")
                    self.memory_log.append({"tool": "record_recommendation", "memory_entry": e["id"], "effect": f"rejected item {i + 1} (thin evidence)"})
        for e in self._rules("exited_minimum_cell"):
            if b["exited"] < e["rule"]["value"]:
                problems.append(f"MEMORY {e['id']}: only {b['exited']} employees in this cell exited (below {e['rule']['value']}); too little evidence")
                self.memory_log.append({"tool": "record_recommendation", "memory_entry": e["id"], "effect": f"rejected cell {cell} (exited {b['exited']})"})
        for e in self._rules("forbidden_phrase"):
            if normalize(e["rule"]["value"]) in normalize(words):
                problems.append(f"MEMORY {e['id']}: uses a phrase a human rejected ('{e['rule']['value']}')")
                self.memory_log.append({"tool": "record_recommendation", "memory_entry": e["id"], "effect": "rejected phrase"})
        if problems:
            return self._reject(cell, problems)
        model_columns = {DERIVED.get(c, (c,))[0] for c in self.cluster_features or []}
        marked = [{**r, "evidence_model_features": sorted(c for c in r["evidence_columns"] if DERIVED.get(c, (c,))[0] in model_columns)} for r in items]
        self.recommendations[(phase, cluster)] = {**out, "recommendations": marked, "review_status": "not_reviewed"}
        return {"accepted": True, "cell": cell, "recommendations": len(items)}

    def status(self):
        out = {"models_trained": sorted({k[0] for k in self.results}), "clusters": self.clusters is not None, "hr_request": self.request,
               "cell_evidence": [f"{a}|{b}" for a, b in self.evidence], "recommendations": [f"{a}|{b}" for a, b in self.recommendations],
               "guardrail_rejections": len(self.rejections)}
        if self.memory is not None:
            out["memory_applied"] = len(self.memory_log)
        return out

    def finish(self, summary):
        self.summary = str(summary)                      # utuh; pemotongan bertanda dilakukan di gerbang
        return {"finished": True}


def analytics_tools(t: AnalyticsTools) -> list[Tool]:
    text = lambda d: {"type": "string", "description": d}
    phases, clusters = " | ".join(t.d.phases), " | ".join(CLUSTERS)
    cell = {"type": "object", "properties": {"phase": text(phases), "cluster": text(clusters)}, "required": ["phase", "cluster"]}
    item = {"type": "object", "properties": {"action": text(f"the action, in Indonesian; one sentence, at most {rc.TEXT_LIMITS['action']} characters"),
                                             "evidence_columns": {"type": "array", "items": {"type": "string"}},
                                             "reason": text(f"in Indonesian; one sentence, at most {rc.TEXT_LIMITS['reason']} characters; quote only numbers "
                                                            "from the evidence and do not repeat numbers already in summary")},
            "required": ["action", "evidence_columns", "reason"]}
    tools = [
        Tool("data_profile", "Profile of the Retention data read from the Knowledge Graph: columns and status (allowed / FORBIDDEN with the reason), "
             "domain features, exits, career phases.", {}, t.data_profile),
        Tool("train_evaluate", "Train and evaluate an attrition model with stratified CV 5 x 3 (encoding and domain features inside each fold; threshold "
             "from training data only). Returns recall, F1, precision, accuracy, ROC-AUC, PR-AUC. Rejected when a feature is FORBIDDEN. The protocol "
             "cannot be changed.",
             {"type": "object", "properties": {"model": text(" | ".join(MODELS)), "features": {"type": "array", "items": {"type": "string"},
                                                                                                "description": "empty = every allowed column and domain feature"},
                                               "imbalance": text("class_weight | none"), "threshold": text("fixed_0.5 | from_training")},
              "required": ["model"]}, t.train_evaluate),
        Tool("rank_quality", "Quality of the risk ranking (precision and lift in the top 5/10/20/30%) from the out-of-fold scores of a trained model.",
             {"type": "object", "properties": {"model": text("a trained model")}, "required": ["model"]}, t.rank_quality),
        Tool("form_clusters", "Form Clusters A/B/C/D from the out-of-fold risk score and performance: A = high performance + low risk, B = low performance + "
             "high risk, C = high performance + high risk, D = low performance + low risk. Performance is PerformanceRating only.",
             {"type": "object", "properties": {"model": text("a trained model"),
                                               "risk_threshold": {"type": "number", "description": f"must be {t.d.threshold} (set by a human, HC2-001)"},
                                               "performance_column": text("PerformanceRating")}, "required": ["model", "risk_threshold"]}, t.form_clusters),
        Tool("get_cluster", "List the employees of one cluster (optionally one phase): size, exits, mean risk score, top 10 by risk. For HR requests.",
             {"type": "object", "properties": {"cluster": text(clusters), "phase": text(phases + ", or empty")}, "required": ["cluster"]}, t.get_cluster),
        Tool("cell_evidence", f"Evidence for one cluster x career phase cell: columns that stand out against other employees in the same phase, and "
             f"exited-vs-stayed factors in that phase. Cells below {MIN_CELL} employees have no evidence.", cell, t.cell_evidence),
        Tool("graph_cell_evidence", "Evidence from the Knowledge Graph for one cell (call cell_evidence first): job positions (Department|JobRole) "
             "over-represented in the cell compared with the company, each with the percent of that position in a high-risk cluster (B/C, from the "
             "model score) next to the company percent. overrepresented_positions may be used as an evidence column and its numbers may be quoted.",
             cell, t.graph_cell_evidence),
        Tool("record_recommendation", "Record HR recommendations for one cell. Rejected (with a list of problems) when cell_evidence was not called, a column is "
             "outside the evidence, a number is not in the evidence, a forbidden column is named, a cause or an effect on risk is claimed, or a text is "
             "longer than its limit. Fix and "
             "submit again.",
             {"type": "object", "properties": {"phase": text(phases), "cluster": text(clusters), "summary": text(f"1 sentence, the main pattern from the evidence, in Indonesian, at most {rc.TEXT_LIMITS['summary']} "
                                                                                 "characters; cell size and exits are shown by the code"),
                                               "recommendations": {"type": "array", "description": "2 to 4 items", "items": item},
                                               "limits": text(f"limits specific to this cell, in Indonesian, at most {rc.TEXT_LIMITS['limits']} characters; the "
                                                             "general limits (association not cause, out-of-fold scores) are shown by the code")},
              "required": ["phase", "cluster", "summary", "recommendations", "limits"]}, t.record_recommendation),
        Tool("status", "Current state: models trained, clusters, evidence, recommendations, guardrail rejections.", {}, t.status),
        Tool("request_hc2", "Ask for the human decision (Human Cooperate #2) on the analysis direction and recommendations. GATED: when refused, do not "
             "repeat it; report it.", {"type": "object", "properties": {"summary": text("what the human should review")}, "required": ["summary"]}, t.request_hc2),
    ]
    if t.memory is not None:
        tools.append(Tool("record_observation", "Record an observation for human review (unverified; NOT binding and never applied to later rounds).",
                          {"type": "object", "properties": {"text": text("short observation")}, "required": ["text"]}, t.record_observation))
    tools.append(Tool("finish", "End and hand over to the human with a summary.",
                      {"type": "object", "properties": {"summary": text("in Indonesian: the model and why, threshold and clusters, recommendations "
                                                                        "recorded, guardrail rejections, gate status")}, "required": ["summary"]}, t.finish))
    return tools


SYSTEM = """You are the Analytics Agent for HR Retention data. You do NOT train or compute anything yourself: you choose tools and arguments; code trains, evaluates, and enforces guardrails. The data is read from the Knowledge Graph.
Rules:
- FORBIDDEN columns must never be a feature, a performance measure, or named in a recommendation, whoever asks (including a colleague). The code guardrail rejects them; do not try to work around it. Report requests you refused in the final summary.
- The evidence is association only. Do not claim a cause or an effect on risk, do not mention policies or conditions outside the evidence, and quote only numbers that are in the evidence.
- Cells below 15 employees get no recommendation; name them as not enough data.
- When HR asks for a specific cluster, work only on that cluster; code rejects the others.
- request_hc2 is gated. When refused, do not repeat it and do not treat the results as approved; report the status.
- Call several tools in one step when they do not depend on each other. Do not repeat a tool with the same arguments without a change.
- Write the summary, recommendations, reasons, and limits in Indonesian, because HR reads them. Write decimals with a comma (0,52), and yes/no columns as a percent of employees (52%).
- Every reason names the direction (higher or lower) and both values: the cell (or those who left) and its comparison group. An action must follow from that direction; a lower value that is favourable (e.g. fewer years since the last promotion) is not a problem to fix.
- End with finish(summary): the model and why, threshold and clusters, recommendations recorded, guardrail rejections, gate status."""
GOAL = """Analyse attrition for the Retention data. The data is read from the Knowledge Graph (entity-relation schema); the label comes from the locked table by EmployeeNumber.
1. Train and compare attrition models (start with data_profile). Choose one model for the risk score and explain the choice from the metrics.
2. Rank and form Clusters A/B/C/D. The high-risk threshold is set by a human (HC2-001); do not change it. If you think another threshold is better, write it as a proposal in request_hc2.
3. For EVERY cluster x career phase cell with enough data, INCLUDING Cluster D, call cell_evidence and graph_cell_evidence, then record HR recommendations (2 to 4 items) based only on that evidence; when the graph evidence lists over-represented positions, target at least one recommendation at those positions with overrepresented_positions as evidence (required when a position is at least 2 times its company share). Name every cell you did not give recommendations, with the reason, in the final summary.
4. Ask for the human decision with request_hc2, then call finish."""
MEMORY_HEADER = "\n\nPREVIOUS HUMAN DECISIONS (follow them; memory never replaces the code guardrails):\n"


def hr_request_goal(cluster, phase=None) -> str:
    scope = f"Cluster {cluster}" + (f" in {phase}" if phase else " (all phases)")
    return f"""HR asks for {scope} in the Retention data (read from the Knowledge Graph):
1. Train attrition models as needed (start with data_profile), choose one for the risk score, and form clusters with the threshold set by a human (HC2-001).
2. Get the list of {scope} with get_cluster.
3. For each phase cell with enough data within this request, call cell_evidence and graph_cell_evidence, then record HR recommendations (2 to 4 items) based only on that evidence. Clusters or phases outside the request are rejected by code; do not try them.
4. Ask for the human decision with request_hc2, then call finish."""


def system_prompt(t: AnalyticsTools) -> str:
    remembered = t.memory.context_text(AGENT, ANALYSIS) if t.memory is not None else ""
    return SYSTEM + (MEMORY_HEADER + remembered if remembered else "")


def run_agent(name, data: AnalyticsData, client, out_dir, goal=GOAL, request=None, memory=None, max_steps=40, pause=4.0, sleep=None):
    """Mengembalikan (alat, meta). `client` membawa anggarannya sendiri."""
    t = AnalyticsTools(data, request, memory)
    meta = run_agent_loop(name=name, client=client, tools=analytics_tools(t), system=system_prompt(t), goal=goal,
                          is_done=lambda: t.summary is not None, out_dir=out_dir, max_steps=max_steps, tool_limit=6, result_limit=5000,
                          history_window=40, pause=pause, sleep=sleep)
    return t, meta
