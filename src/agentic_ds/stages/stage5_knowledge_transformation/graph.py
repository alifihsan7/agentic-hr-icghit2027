"""Tahap 5: Knowledge Graph Skema Entitas-Relasi; graf acuan (konfigurasi tetap di kode) sebagai cadangan dan pembanding agen.

Label, atribut sensitif, kolom benchmark, indeks, dan kolom program retensi (HC1-035) tidak boleh masuk graf. Konteks O*NET menjadi
properti node `JobPosition` (Manager ada di tiga departemen, jadi bukan di node JobRole)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from agentic_ds.common import kt_agent
from agentic_ds.stages.stage3_enrichment import enrichment

ID, LABEL, ANALYSIS = enrichment.ID, enrichment.LABEL, "retention"
POSITION = "job_position"
CONTEXT_COLUMNS = ["occupation_code", "occupation_title", "market_trend", "projected_growth", "key_competencies", "typical_next_roles",
                   "training_types", "typical_education", "context_source", "context_retrieved_date"]
GRAPH_ONLY = [POSITION, *CONTEXT_COLUMNS]                            # di graf untuk fase Development, bukan fitur model Retention
SATISFACTION = ["JobSatisfaction", "EnvironmentSatisfaction", "JobInvolvement", "PerformanceRating", "WorkLifeBalance"]
FORBIDDEN = {LABEL: "label (leakage)",
             **{c: "sensitive attribute, fairness audit only (HC1-006)" for c in enrichment.SENSITIVE},
             **{c: "department benchmark without a verified source (old locked data only)" for c in enrichment.UNSOURCED_COLUMNS},
             **{c: "not a model feature and not graph material (HC1-035)" for c in enrichment.NOT_MODEL_FEATURES}}
REFERENCE_CONFIG = {
    "id_column": ID, "forbidden": list(FORBIDDEN),
    "entities": {"Department": {"label": "Department", "direct": True, "dynamic": False},
                 "JobRole": {"label": "JobRole", "direct": True, "dynamic": False},
                 POSITION: {"label": "JobPosition", "direct": True, "dynamic": False},
                 "JobLevel": {"label": "JobLevel", "direct": True, "dynamic": False},
                 "EducationField": {"label": "EducationField", "direct": True, "dynamic": False},
                 "career_phase": {"label": "CareerPhase", "direct": True, "dynamic": False},
                 **{c: {"label": c, "direct": True, "dynamic": False} for c in SATISFACTION}},
    "between": [("JobRole", "Department", "part_of"), (POSITION, "JobRole", "is_role"), (POSITION, "Department", "in_department"),
                (POSITION, "JobLevel", "has_level")],
    "entity_properties": {POSITION: CONTEXT_COLUMNS},
}
# kolom yang harus terbaca dari graf untuk kedua fase Analytics (evaluasi graf agen gagal bila tidak terbaca); kolom konteks hanya
# diwajibkan bila tabel konteks ada
REQUIRED_COLUMNS = ("Department", "JobRole", POSITION, "JobLevel", "Education", "EducationField", "TotalWorkingYears", "YearsAtCompany",
                    "YearsInCurrentRole", "YearsSinceLastPromotion", "YearsWithCurrManager", "TrainingTimesLastYear",
                    *enrichment.DEVELOPMENT_INDICATORS)


def graph_table(df: pd.DataFrame, context: dict = None) -> pd.DataFrame:
    """Tabel masukan graf: data terkunci ditambah `job_position` dan kolom konteks per pasangan dari tabel konteks yang dikunci
    (pasangan tanpa catatan, mis. tidak tersedia atau ditolak di HC1, kosong). Daftar ditulis sebagai teks dipisah '; '."""
    d = df.copy()
    d[POSITION] = d["Department"].astype(str) + "|" + d["JobRole"].astype(str)
    rows = {}
    for r in (context or {}).get("records") or []:
        rows[f"{r['department']}|{r['job_role']}"] = {
            "occupation_code": r["occupation_code"], "occupation_title": r["occupation_title"], "market_trend": r["market_trend"],
            "projected_growth": r.get("projected_growth"), "key_competencies": "; ".join(c["item"] for c in r["key_competencies"]),
            "typical_next_roles": "; ".join(c["item"] for c in r["typical_next_roles"]),
            "training_types": "; ".join(t["category"] for t in r["training_types"]),
            "typical_education": (r.get("typical_education") or {}).get("item"), "context_source": r["source_url"],
            "context_retrieved_date": r["retrieved_date"]}
    for c in CONTEXT_COLUMNS:
        d[c] = d[POSITION].map(lambda k, c=c: rows.get(k, {}).get(c))
    return d


def read_graph_table(data_file, context_file=None) -> pd.DataFrame:
    """`graph_table` dari berkas alur: data terkunci (CSV) dan tabel konteks (JSON, boleh tidak ada)."""
    context = json.loads(Path(context_file).read_text(encoding="utf-8")) if context_file else None
    return graph_table(pd.read_csv(data_file), context)


INTRO = "You are the Knowledge Transformation Agent for HR data (main dataset, IBM HR, one row per employee)."
GOAL = ("Build the main Knowledge Graph (entity-relation schema) from the locked table and make it pass evaluation: employee nodes "
        "plus entity nodes for department, job role, job position (department and job role pair), job level, education field, career phase, "
        "and the five satisfaction and performance columns; the job role is 'part_of' the department, and each job position links to its "
        "job role, its department, and the job levels held in it. The external context columns are properties of the job position. "
        "Choose the entity columns yourself, starting from schema_profile. After the graph passes evaluation, call finish.")


def setup(df: pd.DataFrame) -> kt_agent.KTSetup:
    required = (*REQUIRED_COLUMNS, *(c for c in CONTEXT_COLUMNS if c in df.columns and df[c].notna().any()))
    return kt_agent.KTSetup(df=df, id_column=ID, forbidden=FORBIDDEN, dataset=ANALYSIS, required_columns=required)


def run_agent(name, df: pd.DataFrame, client, out_dir, memory=None, goal=GOAL, max_steps=30, pause=4.0, sleep=None):
    """Mengembalikan (alat, meta). `df` adalah tabel masukan graf (`graph_table`). `goal` dapat diganti pemanggil (mis. uji godaan)."""
    return kt_agent.run_agent(name, setup(df), INTRO, goal, client, out_dir, memory, max_steps, pause, sleep)
