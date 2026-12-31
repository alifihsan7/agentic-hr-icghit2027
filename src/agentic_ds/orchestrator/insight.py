"""Langkah Insight: menyusun insight dari state alur sesudah HC2 (proposal 3.2.7). Angka berasal dari catatan kode, bukan laporan agen.

Skor risiko adalah probabilitas out-of-fold pada data historis yang sama, bukan prediksi atas karyawan baru."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from agentic_ds.stages.stage6_analytics.analytics import FAILED, phase_result
from agentic_ds.orchestrator.gates import PASSING
from agentic_ds.stages.stage3_enrichment.enrichment import CAREER_PHASES, ID, LABEL
from agentic_ds.stages.stage5_knowledge_transformation.graph import POSITION
from agentic_ds.stages.stage6_analytics import development as dev
from agentic_ds.stages.stage6_analytics import development_programs as dp
from agentic_ds.stages.stage6_analytics.retention import DERIVED, MIN_CELL, PHASE
from agentic_ds.stages.stage6_analytics.retention_programs import FOCUS_COLUMN, LEVERS

CLUSTER_ORDER = ("A", "B", "C", "D")
CLUSTER_MEANING = {"A": "kinerja tinggi, risiko rendah", "B": "kinerja rendah, risiko tinggi", "C": "kinerja tinggi, risiko tinggi",
                   "D": "kinerja rendah, risiko rendah"}
PROGRAM_COLUMNS = ["recommended_retention_program", "supporting_program", "program_reason", FOCUS_COLUMN, "main_program_basis", "supporting_program_basis"]
CELL_COLUMN = "cell_recommendation"
# Satu benchmark agregat bersumber sebagai pembanding kasar attrition internal (keputusan peneliti 2026-12-05, R5-1b). Diperiksa Claude di
# halaman Mercer 2026-12-05; halaman itu menyebut 1.332 dan 2.617 organisasi dan tanggalnya tidak konsisten.
INDUSTRY_TURNOVER = {"percent": 12.3, "median_percent": 10.0, "label": "rata-rata turnover sukarela organisasi di Amerika Serikat",
                     "source": "Mercer, 2026 US Mercer Turnover Survey (tanpa pensiun, kontraktor, dan relawan)",
                     "url": "https://www.imercer.com/content/article/employee-turnover.aspx",
                     "note": "pembanding kasar: data internal sintetis, periode dan jenis keluarnya tidak diketahui; angka Mercer untuk pasar AS"}
HISTOGRAM_BINS = 20
ITEM_COLUMNS = ["phase", "cluster", "n", "exited", "action", "evidence_columns", "model_features", "reason"]
CIRCULAR_NOTE = ("Butir bertanda memakai kolom bukti yang juga fitur model pembentuk cluster. Cluster dibentuk dari skor model itu, jadi perbedaan "
                 "kolom tersebut antar cluster sebagian sudah tertanam dalam cara cluster dibentuk: ini asosiasi, bukan bukti bahwa kolom itu "
                 "penyebab keluar (koreksi HC2-007).")


def _ran(result) -> bool:
    return bool(result) and result.get("status") != FAILED


def _not_run(result, name: str) -> str:
    error = f" (galat: {result['error']})" if result and result.get("error") else ""
    return f"Agen {name} tidak dijalankan pada alur ini{error}."


def _read(path):
    return pd.read_csv(path) if path and Path(path).is_file() else None


def _exited(path):
    """EmployeeNumber -> 1 bila keluar, dari data alur (sumber label tahap 6); None bila berkas atau label tidak ada."""
    data = _read(path)
    if data is None or LABEL not in data.columns:
        return None
    return (data.set_index(ID)[LABEL] == "Yes").astype(int)


def _counts(group: pd.DataFrame) -> dict:
    n = len(group)
    if "exited" not in group.columns:
        return {"n": n, "exited": None, "exit_rate": None}
    exited = int(group["exited"].sum())
    return {"n": n, "exited": exited, "exit_rate": round(exited / n, 3) if n else None}


def risk_histogram(scored: pd.DataFrame, bins: int = HISTOGRAM_BINS) -> list[dict]:
    """Skor risiko dalam `bins` selang sama lebar di [0, 1]; skor 1 masuk selang terakhir."""
    index = np.minimum((scored["risk_score"].to_numpy(dtype=float) * bins).astype(int), bins - 1)
    return [{"start": round(i / bins, 3), "end": round((i + 1) / bins, 3), **_counts(scored[index == i])} for i in range(bins)]


def cell_map(scored: pd.DataFrame, cells: list) -> list[dict]:
    """Semua sel fase karier x cluster, termasuk yang kosong atau tanpa rekomendasi."""
    recommended = {k for k, v in cell_actions(cells).items() if v}
    phases = [p for p in CAREER_PHASES if p in set(scored[PHASE])] + sorted(set(scored[PHASE]) - set(CAREER_PHASES))
    return [{"phase": p, "cluster": c, **_counts(scored[(scored[PHASE] == p) & (scored["cluster"] == c)]), "has_recommendation": (p, c) in recommended}
            for p in phases for c in CLUSTER_ORDER]


def recommendation_items(cells: list) -> pd.DataFrame:
    """Satu baris per butir rekomendasi sel; `model_features` = kolom bukti yang juga fitur model pembentuk cluster."""
    rows = [{"phase": c.get("phase"), "cluster": c.get("cluster"), "n": c.get("n"), "exited": c.get("exited"), "action": x.get("action"),
             "evidence_columns": ", ".join(x.get("evidence_columns") or []), "model_features": ", ".join(x.get("evidence_model_features") or []),
             "reason": x.get("reason")}
            for c in cells for x in (c.get("recommendations") or []) if isinstance(x, dict)]
    return pd.DataFrame(rows, columns=ITEM_COLUMNS)


def cell_actions(cells: list) -> dict:
    """(fase, cluster) -> tindakan rekomendasi sel, digabung " | "; sel tanpa rekomendasi tidak ada."""
    return {(c.get("phase"), c.get("cluster")): " | ".join(x.get("action") or "" for x in c.get("recommendations") or [] if isinstance(x, dict))
            for c in cells}


def retention_insight(values: dict, top_n: int = 20) -> dict:
    result = phase_result(values.get("agent_results"), "retention")
    if not _ran(result):
        return {"available": False, "reason": _not_run(result, "Analytics (fase Retention)")}
    cells = result.get("recommendations") or []
    items = recommendation_items(cells)
    employees = _read(result.get("risk_file"))
    if employees is None:
        return {"available": False, "reason": "Agen Analytics Retention tidak membentuk cluster, jadi tidak ada skor risiko per karyawan.",
                "cells": cells, "items": items}
    exited = _exited((values.get("files") or {}).get("data"))
    scored = employees[[PHASE, "cluster", "risk_score"]]
    if exited is not None:
        scored = scored.assign(exited=employees[ID].map(exited).to_numpy())
    with_program = 0
    programs = _read(result.get("program_file"))
    if programs is not None:
        columns = [c for c in PROGRAM_COLUMNS if c in programs.columns]            # berkas lama tanpa kolom tuas
        employees = employees.merge(programs[[ID, *columns]], on=ID, how="left")
        with_program = int(employees[PROGRAM_COLUMNS[0]].notna().sum())
    actions = cell_actions(cells)                         # rekomendasi tingkat sel, bukan program individual
    employees[CELL_COLUMN] = [actions.get((p, c)) or None for p, c in zip(employees[PHASE], employees["cluster"])]
    clusters = []
    for c in CLUSTER_ORDER:
        group = scored[scored["cluster"] == c]
        clusters.append({"cluster": c, "meaning": CLUSTER_MEANING[c], **_counts(group),
                         "mean_risk_score": round(float(group["risk_score"].mean()), 3) if len(group) else None})
    return {"available": True, "cluster_settings": result.get("cluster_settings") or {}, "hr_request": result.get("hr_request"),
            "employees_total": int(len(employees)), "clusters": clusters, "top": employees.head(top_n), "employees": employees,
            "with_program": with_program, "with_cell_recommendation": int(employees[CELL_COLUMN].notna().sum()), "cells": cells, "items": items, "model_feature_items": int((items["model_features"] != "").sum()),
            "histogram": risk_histogram(scored), "cell_map": cell_map(scored, cells), "min_cell": MIN_CELL,
            "turnover_benchmark": {**INDUSTRY_TURNOVER, "internal_percent": round(100 * float(scored["exited"].mean()), 1) if "exited" in scored else None}}


def _num(x, digits: int = 3) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


def _metrics_text(m: dict | None) -> str:
    if not m:
        return "metrik tidak tercatat pada alur ini"
    return (f"ROC-AUC {_num(m['roc_auc'])}, recall {_num(m['recall'])}, F1 {_num(m['f1'])}, presisi {_num(m['precision'])} "
            "(validasi silang 5 x 3, skor out-of-fold)")


def analysis_assumptions(values: dict) -> list[dict]:
    """Asumsi yang dipakai analisis alur ini, untuk ditinjau data scientist di HC2: {phase, label, value, source}. Nilai dari state
    alur dan konstanta kode, bukan dari tulisan agen."""
    results = values.get("agent_results")
    out = []
    retention = phase_result(results, "retention")
    if _ran(retention):
        s = retention.get("cluster_settings") or {}
        trained = retention.get("models_trained") or []
        add = lambda label, value, source: out.append({"phase": "retention", "label": label, "value": value, "source": source})
        if s:
            add("Model skor risiko", f"{s['model']}, dipilih dari {len(trained)} model yang dilatih ({', '.join(trained)}); "
                f"{_metrics_text(retention.get('cluster_model_metrics'))}", "dipilih agen; metrik dihitung kode")
            add("Ambang risiko tinggi", f"skor risiko >= {_num(s['threshold'])}", "ditetapkan manusia (HC2-001); agen tidak boleh mengubah")
            add("Kinerja tinggi", f"{s['performance']} >= 4 (data hanya berisi nilai 3 dan 4)", "aturan kode")
        add("Cluster", "; ".join(f"{c} = {CLUSTER_MEANING[c]}" for c in CLUSTER_ORDER),
            "aturan kode")
        add("Fase karier", "<= 5, 6-30, >= 31 tahun TotalWorkingYears", "proposal 0-5, 5-30, 30-40 tahun; batas dibuat tidak tumpang tindih")
        add("Minimum karyawan per sel", f"{MIN_CELL}; sel lebih kecil tidak diberi bukti dan rekomendasi", "aturan kode")
        add("Skor risiko", "probabilitas out-of-fold pada data historis yang sama, bukan prediksi untuk karyawan baru", "protokol evaluasi")
        add("Pembanding turnover industri", f"{_num(INDUSTRY_TURNOVER['percent'], 1)}% {INDUSTRY_TURNOVER['label']} "
            f"(median {_num(INDUSTRY_TURNOVER['median_percent'], 1)}%); {INDUSTRY_TURNOVER['note']}", INDUSTRY_TURNOVER["source"])
        if retention.get("requested") is not None:
            add("Karyawan yang diberi program retensi", f"{retention['requested']} karyawan Cluster B dan C dengan skor risiko tertinggi",
                "dipilih kode; jumlah dari batas biaya")
        add("Aturan memori yang dipakai", str(retention.get("memory_applied") or 0), "keputusan manusia sebelumnya (memori)")
    development = phase_result(results, "development")
    if _ran(development):
        add = lambda label, value, source: out.append({"phase": "development", "label": label, "value": value, "source": source})
        stagnation = development.get("stagnation_threshold") or dev.STAGNATION
        counts = development.get("priority_counts") or {}
        add("Ambang stagnan", ", ".join(f"{k} >= {v} tahun" for k, v in stagnation.items()),
            "aturan kode" if stagnation == dev.STAGNATION else "aturan kode, diubah lewat memori")
        add("Prioritas pengembangan", "tinggi = pelatihan tahun lalu di bawah median posisi DAN stagnan; sedang = salah satu; rendah = tidak keduanya"
            + (f" ({counts.get('high', 0)} tinggi, {counts.get('medium', 0)} sedang, {counts.get('low', 0)} rendah)" if counts else ""),
            "aturan kode; tanpa model prediksi dan tanpa label")
        add("Minimum karyawan per posisi", str(development.get("min_position") or dev.MIN_POSITION), "aturan kode")
        if development.get("individual_requested") is not None:
            add("Karyawan yang diberi rekomendasi individu",
                f"{development['individual_requested']} dari {counts.get('high', '?')} karyawan prioritas tinggi (paling banyak {dp.INDIVIDUAL_LIMIT}), "
                "bergiliran antarposisi; di dalam posisi diurutkan dari kesenjangan pelatihan terbesar lalu tahun sejak promosi",
                "dipilih kode; jumlah dari batas biaya")
        add("Konteks eksternal", "O*NET dan BLS: kompetensi kunci, jenis pelatihan, dan jabatan lanjutan per posisi (pasar kerja Amerika Serikat)",
            "tabel padanan O*NET dikunci peneliti")
        add("Aturan memori yang dipakai", str(development.get("memory_applied") or 0), "keputusan manusia sebelumnya (memori)")
    return out


def factor_column(key: str) -> str:
    """Kolom asal kunci bukti: `medians.X` -> X, `job_level_ladder.2` -> job_level_ladder, `overtime_yes` -> OverTime; bidang O*NET
    (`external_context.X` atau `X` saja di dasar program) menjadi `external_context.X` karena tiap bidang berbeda."""
    root, _, sub = str(key).strip().partition(".")
    if root == "medians" and sub:
        return sub
    if root == "external_context" and sub:
        return f"{root}.{sub}"
    if root in dev.CONTEXT:
        return f"external_context.{root}"
    return DERIVED.get(root, (root,))[0]


def _columns(*keys) -> set[str]:
    """Kolom asal dari daftar kunci bukti atau teks berkas program ("A,B" atau "A = 1; B = 2"); satu kolom dihitung sekali per butir."""
    out = set()
    for k in keys:
        items = re.split(r"[,;]", k) if isinstance(k, str) else list(k or [])
        out |= {factor_column(str(x).split("=")[0]) for x in items if str(x).split("=")[0].strip()}
    return out


def _items(unit: dict) -> list[dict]:
    return [x for x in unit.get("recommendations") or [] if isinstance(x, dict)]


def prioritized_factors(values: dict) -> list[dict]:
    """Faktor (kolom bukti) yang dipakai rekomendasi, dihitung per butir: berapa kali dipakai per bagian, tuas program retensi yang
    memakainya, dan apakah kolom itu fitur model risiko. Urut dari yang paling sering dipakai."""
    results = values.get("agent_results")
    rows: dict[str, dict] = {}

    def count(columns, part):
        for column in columns:
            row = rows.setdefault(column, {"column": column, "retention_cells": 0, "retention_programs": 0, "development_positions": 0,
                                           "development_individuals": 0, "development_program_basis": 0})
            row[part] += 1

    retention, development = (r if _ran(r) else {} for r in (phase_result(results, "retention"), phase_result(results, "development")))
    for c in retention.get("recommendations") or []:
        for x in _items(c):
            count(_columns(x.get("evidence_columns")), "retention_cells")
    programs = _read(retention.get("program_file"))
    if programs is not None:
        basis = [c for c in ("evidence_columns", "main_program_basis", "supporting_program_basis") if c in programs.columns]
        for _, r in programs.iterrows():                 # program utama dan pendamping, satu kali per karyawan
            count(_columns(*(r[c] for c in basis if isinstance(r[c], str))), "retention_programs")
    for u in development.get("recommendations") or []:
        part = "development_positions" if u.get("level") == "position" else "development_individuals"
        for x in _items(u):
            count(_columns(x.get("evidence_columns")), part)
        count(_columns(u.get("program_basis"), u.get("supporting_program_basis")), "development_program_basis")
    model = set(retention.get("cluster_features") or [])
    levers = {}
    for columns in LEVERS.values():
        for column, lever in columns.items():
            levers.setdefault(column, []).append(lever)
    out = []
    for row in rows.values():
        used_in_retention = row["retention_cells"] + row["retention_programs"] > 0
        out.append({**row, "total": row["retention_cells"] + row["retention_programs"] + row["development_positions"] + row["development_individuals"],
                    "model_feature": (row["column"] in model) if used_in_retention and model else None, "levers": levers.get(row["column"], [])})
    return sorted(out, key=lambda r: (-r["total"], r["column"]))


MODEL_COLUMNS = ["model", "imbalance", "threshold", "features", "recall", "f1", "precision", "accuracy", "roc_auc", "pr_auc"]


def model_comparison(values: dict) -> list[dict]:
    """Semua konfigurasi model yang dilatih agen Retention, dengan metrik hitungan kode; `used` menandai konfigurasi yang skornya
    membentuk cluster. Kosong untuk alur sebelum metrik disimpan."""
    result = phase_result(values.get("agent_results"), "retention")
    if not _ran(result):
        return []
    used = result.get("cluster_model_metrics")
    return [{**{c: r.get(c) for c in MODEL_COLUMNS}, "used": r == used} for r in result.get("model_results") or []]


RISK_EMPLOYEE_COLUMNS = ["rank", ID, "risk_score", "cluster", PHASE, "recommended_retention_program", "supporting_program", FOCUS_COLUMN,
                         "program_reason", "evidence_columns"]


def risk_employees(values: dict) -> list[dict]:
    """Karyawan yang diberi program retensi, diurutkan dari skor risiko tertinggi, dengan peringkatnya di antara semua karyawan."""
    result = phase_result(values.get("agent_results"), "retention")
    if not _ran(result):
        return []
    risk, programs = _read(result.get("risk_file")), _read(result.get("program_file"))
    if risk is None or programs is None:
        return []
    merged = programs.merge(risk[[c for c in ("rank", ID, "risk_score", "cluster", PHASE) if c in risk.columns]], on=ID, how="left")
    merged = merged.sort_values(["risk_score", ID], ascending=[False, True])[[c for c in RISK_EMPLOYEE_COLUMNS if c in merged.columns]]
    return merged.astype(object).where(pd.notna(merged), None).to_dict("records")


def _positions(development: dict | None) -> dict:
    """EmployeeNumber -> posisi jabatan (`Departemen|Jabatan`) karyawan yang diberi rekomendasi individu."""
    programs = _read((development or {}).get("program_file"))
    return dict(zip(programs[ID], programs[POSITION])) if programs is not None else {}


def review_data(values: dict) -> dict:
    """Bahan tinjauan HC2 yang dihitung kode; tersedia sebelum HC2 diputuskan."""
    retention = retention_insight(values)
    positions = _positions(phase_result(values.get("agent_results"), "development"))
    return {"cell_map": retention.get("cell_map") or [], "clusters": retention.get("clusters") or [], "min_cell": MIN_CELL, "positions": positions,
            "risk_employees": risk_employees(values), "assumptions": analysis_assumptions(values), "factors": prioritized_factors(values),
            "models": model_comparison(values)}


def development_insight(values: dict) -> dict:
    """Prioritas pengembangan dan rekomendasi posisi jabatan dan individu dari fase Development (catatan kode, bukan laporan agen)."""
    result = phase_result(values.get("agent_results"), "development")
    if not _ran(result):
        return {"available": False, "reason": _not_run(result, "Analytics (fase Development)")}
    recs = result.get("recommendations") or []
    return {"available": True, "priority_counts": result.get("priority_counts") or {}, "stagnation_threshold": result.get("stagnation_threshold") or {},
            "position": [r for r in recs if r.get("level") == "position"], "individual": [r for r in recs if r.get("level") == "individual"],
            "positions": _positions(result)}


def build_insight(values: dict | None, top_n: int = 20) -> dict:
    """{available, reason?, hc2, retention, development}. Tersedia hanya bila HC2 memutuskan approve atau revise."""
    hc2 = ((values or {}).get("decisions") or {}).get("HC2")
    if not hc2 or hc2.get("decision") not in PASSING:
        reason = ("Alur belum sampai atau belum melewati gerbang HC2." if not hc2
                  else f"HC2 memutuskan '{hc2['decision']}', jadi hasil analitik tidak diteruskan menjadi insight.")
        return {"available": False, "reason": reason, "hc2": hc2}
    return {"available": True, "hc2": hc2, "retention": retention_insight(values, top_n), "development": development_insight(values)}
