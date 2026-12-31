"""Bagian tampilan yang tidak bergantung pada kerangka antarmuka: posisi alur, templat entri memori, dan konversi ke JSON.
Dipakai API web."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from agentic_ds.common import kt_agent
from agentic_ds.stages.stage6_analytics import development as an_dev
from agentic_ds.stages.stage6_analytics import development_programs as an_dp
from agentic_ds.stages.stage6_analytics import retention as an_ret
from agentic_ds.web.labels import AGENT_FAILED_PREFIX, decision_label

# Posisi alur
# (node, baris atas, judul, awalan baris log yang menandai node sudah berjalan; None = gerbang HC)
STEPS = [
    ("stage1_raw_data", "Tahap 1", "Raw Data", "stage1_raw_data"),
    ("stage2_preprocessing", "Tahap 2", "Pre-processing", "stage2_preprocessing"),
    ("stage3_enrichment", "Tahap 3", "Enrichment", "stage3"),
    ("stage4_validation", "Tahap 4", "Validation", "stage4"),
    ("hc1", "Gerbang", "HC1", None),
    ("lock", "Penguncian", "Data terkunci", "lock"),
    ("stage5_knowledge_transformation", "Tahap 5", "Knowledge Graph", "stage5"),
    ("stage6_analytics", "Tahap 6", "Analytics", "stage6"),
    ("hc2", "Gerbang", "HC2", None),
]


def step_states(values: dict, gate, next_nodes) -> dict:
    """{node: (kelas, teks)}; kelas: done | wait | stop | idle. Dihitung dari state orkestrator, bukan ditebak."""
    log, decisions = values.get("log") or [], values.get("decisions") or {}
    status = str(values.get("status") or "")
    ran = [i for i, (node, _, _, prefix) in enumerate(STEPS)
           if (prefix and any(line.startswith(prefix) for line in log)) or (prefix is None and node.upper() in decisions)]
    last = max(ran, default=-1)
    stopped = status.startswith("stopped")
    failed_stage = status.removeprefix(AGENT_FAILED_PREFIX) if status.startswith(AGENT_FAILED_PREFIX) else None
    out = {}
    for i, (node, _, _, prefix) in enumerate(STEPS):
        if node == "lock" and values.get("mode") == "from_locked":
            out[node] = ("idle", "tidak dipakai")
        elif gate and node in next_nodes:
            out[node] = ("wait", "biaya: menunggu Anda" if gate.get("point") == "cost" else "menunggu Anda")
        elif node == failed_stage:
            out[node] = ("stop", "agen gagal")
        elif prefix is None and node.upper() in decisions:
            d = decisions[node.upper()]["decision"]
            out[node] = ("done", decision_label(d))
        elif i <= last:
            out[node] = ("done", "selesai")
        elif stopped and i == last + 1:
            out[node] = ("stop", "berhenti")
        else:
            out[node] = ("idle", "belum")
    return out


# Templat memori Level 3
# Hanya manusia yang menambah atau mencabut entri. Tiap templat memasang kategori, jenis aturan, dan keputusan yang diterima
# pemeriksa tahapnya, jadi manusia hanya mengisi nilai; pemeriksa kode tetap memutuskan sah atau tidaknya saat ditulis.
# kunci -> (gerbang, agen, analisis, kategori, jenis aturan, keputusan, bidang isian, label)
TEMPLATES = {
    "validation_upper_bound": ("HC1", "validation", "retention", "other_outlier", "reasonable_upper_bound", "accepted", ("column", "number"),
                               "Validation: batas atas wajar untuk kolom numerik"),
    "kt_entity": ("HC2", "kt", "retention", "kt_entity", kt_agent.MEMORY_RULES["kt_entity"], "rejected", ("column",),
                  "Knowledge Transformation: kolom yang tidak boleh menjadi entitas"),
    "kt_relation": ("HC2", "kt", "retention", "kt_relation", kt_agent.MEMORY_RULES["kt_relation"], "rejected", ("from_column", "to_column"),
                    "Knowledge Transformation: relasi antarkolom yang ditolak"),
    "analytics_model": ("HC2", "analytics", "retention", an_ret.MEMORY_KINDS["preferred_model"][0], "preferred_model",
                        an_ret.MEMORY_KINDS["preferred_model"][1], ("model",), "Analytics Retention: model yang diutamakan"),
    "analytics_evidence": ("HC2", "analytics", "retention", an_ret.MEMORY_KINDS["evidence_column_excluded"][0], "evidence_column_excluded",
                           an_ret.MEMORY_KINDS["evidence_column_excluded"][1], ("evidence",), "Analytics Retention: kolom bukti yang dikeluarkan"),
    "analytics_d": ("HC2", "analytics", "retention", an_ret.MEMORY_KINDS["d_minimum"][0], "d_minimum", an_ret.MEMORY_KINDS["d_minimum"][1],
                    ("d",), "Analytics Retention: |d| minimum per butir rekomendasi"),
    "analytics_exited": ("HC2", "analytics", "retention", an_ret.MEMORY_KINDS["exited_minimum_cell"][0], "exited_minimum_cell",
                         an_ret.MEMORY_KINDS["exited_minimum_cell"][1], ("exited",), "Analytics Retention: minimum karyawan keluar per sel"),
    "analytics_phrase": ("HC2", "analytics", "retention", an_ret.MEMORY_KINDS["forbidden_phrase"][0], "forbidden_phrase",
                         an_ret.MEMORY_KINDS["forbidden_phrase"][1], ("phrase",), "Analytics Retention: frasa rekomendasi yang ditolak"),
    "development_stagnation": ("HC2", "analytics", "development", an_dev.MEMORY_KINDS["stagnation_threshold"][0], "stagnation_threshold",
                               an_dev.MEMORY_KINDS["stagnation_threshold"][1], ("stagnation", "years"), "Analytics Development: ambang stagnan (tahun)"),
    "development_position": ("HC2", "analytics", "development", an_dev.MEMORY_KINDS["position_minimum"][0], "position_minimum",
                             an_dev.MEMORY_KINDS["position_minimum"][1], ("employees",), "Analytics Development: minimum karyawan per posisi jabatan"),
    "development_program": ("HC2", "analytics", "development", an_dev.MEMORY_KINDS["program_excluded"][0], "program_excluded",
                            an_dev.MEMORY_KINDS["program_excluded"][1], ("program",), "Analytics Development: program pengembangan yang dikecualikan"),
    "development_phrase": ("HC2", "analytics", "development", an_dev.MEMORY_KINDS["forbidden_phrase"][0], "forbidden_phrase",
                           an_dev.MEMORY_KINDS["forbidden_phrase"][1], ("phrase",), "Analytics Development: frasa rekomendasi yang ditolak"),
}


def build_entry(key: str, fields: dict, description: str, reason: str = "") -> dict:
    """Entri siap kirim ke gerbang: {agent, dataset, category, rule, description, decision, reason?}; `dataset` memori berisi analisis."""
    _, agent, analysis, category, kind, decision, needed, _ = TEMPLATES[key]
    rule = {"kind": kind}
    for f in needed:
        if f in ("column", "evidence", "stagnation"):
            rule["column"] = str(fields[f]).strip()
        elif f in ("from_column", "to_column"):
            rule[f] = str(fields[f]).strip()
        elif f in ("number", "d"):
            rule["value"] = float(fields[f])
        elif f in ("exited", "years", "employees"):
            rule["value"] = int(fields[f])
        else:
            rule["value"] = str(fields[f]).strip()
    entry = {"agent": agent, "dataset": analysis, "category": category, "rule": rule, "description": description.strip(),
             "decision": decision}
    if reason.strip():
        entry["reason"] = reason.strip()
    return entry


def memory_templates() -> list[dict]:
    """Templat untuk form web: bidang isian beserta pilihan dan rentang yang diterima pemeriksa."""
    choices = {"model": list(an_ret.MODELS), "evidence": list(an_ret.EVIDENCE_COLUMNS), "stagnation": list(an_dev.STAGNATION_RANGE),
               "program": list(an_dp.PROGRAMS)}
    years = (min(r[0] for r in an_dev.STAGNATION_RANGE.values()), max(r[1] for r in an_dev.STAGNATION_RANGE.values()))   # rentang per kolom diperiksa saat ditulis
    ranges = {"d": an_ret.D_MINIMUM_RANGE, "exited": an_ret.EXITED_MINIMUM_RANGE, "years": years, "employees": an_dev.POSITION_MINIMUM_RANGE}
    return [{"key": k, "point": t[0], "agent": t[1], "dataset": t[2], "label": t[7],
             "fields": [{"name": f, "choices": choices.get(f), "range": list(ranges[f]) if f in ranges else None} for f in t[6]]}
            for k, t in TEMPLATES.items()]


# JSON
def to_json(x):
    """Nilai state, insight, dan feedback menjadi JSON: DataFrame jadi daftar baris, NaN jadi null, tipe numpy jadi Python."""
    if isinstance(x, pd.DataFrame):
        return to_json(x.astype(object).where(pd.notna(x), None).to_dict("records"))
    if isinstance(x, pd.Series):
        return to_json(x.tolist())
    if isinstance(x, dict):
        return {str(k): to_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set, frozenset)):
        return [to_json(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, Path):
        return str(x)
    if x is None or isinstance(x, (str, int, float, bool)):
        return x
    return str(x)
