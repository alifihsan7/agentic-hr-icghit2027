"""Penjalan agen untuk orkestrator: klien disuntikkan lewat `AgentSettings`, hasil diringkas menjadi tipe sederhana untuk state.

Tiap agen memakai klien baru dengan anggaran dari batas yang disetujui. Agen yang gagal menghentikan alur di akhir tahapnya
(`agent_failed`); hasil dan galatnya tetap tersimpan di state."""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

from agentic_ds.common.llm import Budget, OpenAICompatible
from agentic_ds.common.text import truncate_marked
from agentic_ds.stages.stage6_analytics.analytics import FAILED, PHASES

STAGE_AGENTS = {
    "stage3_enrichment": ("enrichment",),
    "stage4_validation": ("validation",),
    "stage5_knowledge_transformation": ("knowledge_transformation",),
    "stage6_analytics": ("analytics",),
}
AGENTS = tuple(a for names in STAGE_AGENTS.values() for a in names)
DEFAULT_LIMITS = {"max_calls": 40, "max_tokens": 300_000}
DEFAULT_SIZES = {"retention": 30}     # karyawan B+C berisiko tertinggi yang mendapat program retensi
SIZE_OF = {"analytics": "retention"}
GATE_SUMMARY_CHARS = 1500
PHASE_STATUS = ("feature_status", "program_status", "context_status")
SERVICE_DOWN = ("stopped: QuotaExceeded", "stopped: ServiceUnavailable", "stopped: AccessDenied")   # status loop bila model tetap menolak (kuota, layanan mis. 503 kapasitas, atau akses ditolak)


def agent_failed(result: dict) -> bool:
    """True bila agen tidak menghasilkan apa pun yang dapat dipakai karena galat atau layanan model tidak tersedia.
    Berhenti karena batas langkah atau token yang disetujui bukan kegagalan: hasil sebagian ditinjau manusia di gerbang."""
    if any(agent_failed(r) for r in (result.get("phases") or {}).values()):
        return True
    return result["status"] in (FAILED,) or result.get("context_status") == FAILED or any(
        str(result.get(k) or "").startswith(SERVICE_DOWN) for k in ("status", *PHASE_STATUS))


@dataclass
class AgentSettings:
    """`client_factory(name, trace_dir, limits) -> Provider`; `fetch(url) -> halaman`: pengambil halaman O*NET untuk Enrichment fase 2
    (None = ambil dari web dengan cache alur)."""
    client_factory: Callable
    fetch: Optional[Callable[[str], dict]] = None
    sleep: Optional[Callable[[float], None]] = None
    pause: float = 4.0

    def client(self, name: str, out_dir, limits: dict):
        return self.client_factory(name, Path(out_dir), limits)


def real_client_factory(base_url: str, model: str) -> Callable:
    """Satu-satunya tempat panggilan berbayar dimulai; kunci dibaca `common.llm` saat klien dibuat."""
    def build(name, trace_dir, limits):
        trace_dir.mkdir(parents=True, exist_ok=True)
        return OpenAICompatible(model=model, base_url=base_url, budget=Budget(max_calls=limits["max_calls"], max_tokens=limits["max_tokens"]),
                                trace=trace_dir / f"trace_llm_{name}.jsonl")
    return build


def limits_for(state: dict, agent: str) -> dict:
    return {**DEFAULT_LIMITS, **(state.get("limits") or {}).get(agent, {})}


def loops(agent: str, size: int = 0, context: bool = False) -> int:
    """Jumlah loop agen yang masing-masing mendapat batas penuh; plafon total = batas x loop."""
    if agent == "enrichment":
        return 1 + int(context)
    if agent == "analytics":
        from agentic_ds.stages.stage6_analytics import development_programs as dp
        from agentic_ds.stages.stage6_analytics import retention_programs as rp

        return len(PHASES) + -(-int(size) // rp.BLOCK_SIZE) + -(-dp.INDIVIDUAL_LIMIT // dp.BLOCK_SIZE)
    return 1


def size_for(state: dict, key: str) -> int:
    return int({**DEFAULT_SIZES, **(state.get("sizes") or {})}[key])


def keep_summary(result: dict, text, out_dir: Path, agent: str) -> dict:
    """Ringkasan agen utuh selalu ditulis ke berkas (semua agen sama); yang masuk state dipotong bila panjang, dengan penanda
    yang menyebut berkas itu."""
    text = "" if text is None else str(text)
    f = Path(out_dir) / f"agent_summary_{agent}.txt"
    f.write_text(text, encoding="utf-8")
    result["summary_file"] = str(f)
    if len(text) > GATE_SUMMARY_CHARS:
        text = truncate_marked(text, GATE_SUMMARY_CHARS, f"truncated for the gate; full text in {f}")
    result["summary"] = text
    return result


def simple(value):
    """Nilai yang aman untuk checkpoint (tanpa numpy, tuple, atau objek)."""
    return json.loads(json.dumps(value, ensure_ascii=False, default=lambda v: v.item() if isinstance(v, np.generic) else str(v)))


def run_safely(agent: str, out_dir: Path, function: Callable) -> dict:
    """Pengecualian ditangkap luas dengan sengaja agar galat terlihat di gerbang."""
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        return simple({"agent": agent, **function()})
    except Exception as e:                                                   # noqa: BLE001
        return {"agent": agent, "status": FAILED, "error": f"{type(e).__name__}: {e}"[:400]}


def _meta(meta: dict) -> dict:
    return {"status": meta["status"], "steps": meta["steps"], "calls": meta.get("calls"), "tokens": meta.get("tokens")}


# Tahap 3
def retention_enrichment(settings: AgentSettings, df: pd.DataFrame, limits: dict, out_dir: Path, name: str, correction: Optional[str] = None):
    """Fase fitur domain Enrichment Agent (usulan belum disetujui). Mengembalikan (ringkasan, spesifikasi fitur usulan).
    `correction`: catatan koreksi HC1 untuk putaran ulang."""
    from agentic_ds.stages.stage3_enrichment import enrichment as r

    f = r.run_agent(name, df, settings.client(f"{name}_features", out_dir, limits), out_dir, correction=correction)
    summary = {**_meta(f["meta"]), "feature_status": f["meta"]["status"], "proposals": len(f["spec"]), "rejected_proposals": f["rejected"],
               "guardrail_rejections": f["guardrail_rejections"]}
    return keep_summary(summary, f["summary"], out_dir, "enrichment"), f["spec"]


def context_enrichment(settings: AgentSettings, matches: dict, levels: dict, limits: dict, out_dir: Path, name: str, cache_dir,
                       correction: Optional[str] = None) -> tuple:
    """Fase konteks eksternal Enrichment Agent: (ringkasan, tabel konteks). `correction`: catatan koreksi HC1."""
    from agentic_ds.stages.stage3_enrichment import external_context as xc

    fetch = settings.fetch or xc.cached_fetch(cache_dir)
    t, meta = xc.run_context(name, matches, levels, settings.client(f"{name}_context", out_dir, limits), out_dir, fetch,
                             pause=settings.pause, sleep=settings.sleep, correction=correction)
    summary = {**_meta(meta), "records": len(t.records), "unavailable": len(t.unavailable), "rejected": len(t.rejections)}
    return keep_summary(summary, t.summary, out_dir, "enrichment_context"), xc.context_table(t)


def merge_context(enrichment: Optional[dict], context: dict) -> dict:
    """Ringkasan Enrichment Agent dengan fase konteks: kunci `context_*`, langkah dan token dijumlah, status = status fase pertama yang
    tidak selesai (gagal bila fase konteks gagal)."""
    base = dict(enrichment or {"agent": "enrichment", "status": "finished", "steps": 0, "tokens": 0})
    base.update(context_status=context["status"], context_records=context.get("records"), context_unavailable=context.get("unavailable"),
                context_rejected=context.get("rejected"), context_summary=context.get("summary"))
    if context["status"] == FAILED:
        return {**base, "status": FAILED, "context_error": context.get("error")}
    base["steps"] = int(base.get("steps") or 0) + int(context.get("steps") or 0)
    base["tokens"] = int(base.get("tokens") or 0) + int(context.get("tokens") or 0)
    if base["status"] == "finished" and context["status"] != "finished":
        base["status"] = context["status"]
    return base


# Tahap 4
def _findings(t) -> dict:
    return {"findings": len(t.findings), "findings_by_category": dict(Counter(f["category"] for f in t.findings)),
            "flagged_employees": len({i for f in t.findings for i in f["ids"]}),
            "recorded_findings": [{k: f[k] for k in ("category", "column", "severity", "evidence")} | {"employees": len(f["ids"])} for f in t.findings]}


def validation(settings, df, reference, feature_spec, memory, limits, out_dir, name):
    from agentic_ds.stages.stage4_validation import validation as v

    t, meta = v.run_agent(name, df, settings.client(name, out_dir, limits), out_dir, reference=reference, feature_spec=feature_spec or None,
                          memory=memory, pause=settings.pause, sleep=settings.sleep)
    return keep_summary({**_meta(meta), **_findings(t), "memory_applied": len(t.memory_log)}, t.summary, out_dir, "validation")


# Tahap 5
def knowledge_transformation(settings, module, df, memory, limits, out_dir, name):
    """Mengembalikan (ringkasan, konfigurasi graf agen bila lulus evaluasi atau None). Penyimpanan ke Neo4j dilakukan orkestrator."""
    t, meta = module.run_agent(name, df, settings.client(name, out_dir, limits), out_dir, memory=memory, pause=settings.pause, sleep=settings.sleep)
    passed = bool(t.evaluation and t.evaluation.get("passed"))
    summary = keep_summary({**_meta(meta), "configured": t.cfg is not None, "assembled": t.nodes is not None, "passed": passed,
                            "nodes": len(t.nodes) if t.nodes else None, "relations": len(t.rels) if t.rels else None,
                            "guardrail_rejections": len(t.rejections), "memory_applied": len(t.memory_log),
                            "observations": list(t.observations)}, t.summary, out_dir, "knowledge_transformation")
    return summary, (t.cfg if passed else None)


# Tahap 6
def development_programs(settings, data, limits, out_dir, name, memory=None) -> dict:
    """Rekomendasi individu dan program pengembangan untuk karyawan prioritas tinggi pilihan kode, per blok; `limits` berlaku per
    blok. Ringkasan dengan `program_file` (CSV per karyawan, urut pilihan kode)."""
    from agentic_ds.stages.stage6_analytics import development_programs as dp

    ids = dp.select_employees(data, dp.INDIVIDUAL_LIMIT)
    if not ids:
        return {"status": "skipped: no high-priority employee", "requested": 0, "file": None, "recommendations": {}, "steps": 0, "tokens": 0,
                "rejected_recommendations": 0, "guardrail_rejections": 0, "memory_applied": 0, "observations": [], "counts": {}}
    blocks = -(-len(ids) // dp.BLOCK_SIZE)
    p = dp.run_blocks(f"{name}_programs", data, ids, lambda block, block_name: settings.client(block_name, out_dir, limits), Path(out_dir) / "programs",
                      memory=memory, token_total_limit=limits["max_tokens"] * blocks, pause=settings.pause, sleep=settings.sleep)
    table = dp.recommendations_frame(data, ids, p["recommendations"])
    f = Path(out_dir) / "development_programs.csv"
    table.to_csv(f, index=False)
    return {**p, "requested": len(ids), "file": str(f), "counts": dict(Counter(table["development_program"])) if len(table) else {}}


def development_analytics(settings, data, limits, out_dir, name, memory=None):
    """Fase Development Analytics Agent: loop rekomendasi posisi, lalu rekomendasi individu dan program per blok. `memory` sama
    dengan yang dipakai `prepare_data` (ambang stagnan)."""
    from agentic_ds.stages.stage6_analytics import development as dev

    t, meta = dev.run_agent(name, data, settings.client(name, out_dir, limits), out_dir, memory=memory, pause=settings.pause, sleep=settings.sleep)
    p = development_programs(settings, data, limits, out_dir, name, memory)
    individual = [{"level": "individual", "subject": k, **v} for k, v in sorted(p["recommendations"].items())]
    counts = data.table["priority"].value_counts()
    base = _meta(meta)
    status = next((x for x in (base["status"], p["status"]) if x != "finished" and not x.startswith("skipped")), "finished")
    return keep_summary({**base, "status": status, "steps": int(base["steps"] or 0) + p["steps"], "tokens": int(base["tokens"] or 0) + p["tokens"],
                         "loop_calls": base["calls"], "loop_tokens": base["tokens"],
                         "program_status": p["status"], "individual_requested": p["requested"], "program_file": p["file"], "program_counts": p["counts"],
                         "priority_counts": {k: int(counts.get(k, 0)) for k in (dev.HIGH, dev.MEDIUM, dev.LOW)},
                         "stagnation_threshold": data.stagnation, "min_position": t.min_position, "position_recommendations": len(t.position_recommendations),
                         "individual_recommendations": len(individual), "recommendations": dev.recommendations(t) + individual,
                         "guardrail_rejections": len(t.rejections) + p["guardrail_rejections"],
                         "rejected_recommendations": len(t.rejected_recommendations) + p["rejected_recommendations"],
                         "hc2_requests": len(t.hc2_requests), "memory_applied": len(t.memory_log) + p["memory_applied"] if memory is not None else None,
                         "observations": list(t.observations) + p["observations"]}, t.summary, out_dir, "analytics_development")


def employee_risk_table(t) -> pd.DataFrame:
    """Peringkat risiko per karyawan dari skor model pembentuk cluster (out-of-fold); tanpa label dan kolom terlarang."""
    from agentic_ds.stages.stage6_analytics import retention as an

    table, s = t.d.table, np.asarray(t.scores[t.cluster_settings["model"]], dtype=float)
    performance = t.cluster_settings["performance"]
    d = pd.DataFrame({an.ID: table[an.ID].astype(int).to_numpy(), "risk_score": np.round(s, 4), "cluster": t.clusters.to_numpy(),
                      performance: table[performance].to_numpy(), an.PHASE: table[an.PHASE].to_numpy()})
    d = d.sort_values(["risk_score", an.ID], ascending=[False, True]).reset_index(drop=True)
    d.insert(0, "rank", range(1, len(d) + 1))
    return d


def retention_cells(t, keys=None) -> list[dict]:
    """Rekomendasi sel Retention seperti di `agent_results`; `keys` membatasi ke sel (phase, cluster) tertentu."""
    cells = []
    for (phase, cluster), r in sorted(t.recommendations.items()):
        if keys is None or (phase, cluster) in keys:
            b = t.evidence.get((phase, cluster), {})
            cells.append({"phase": phase, "cluster": cluster, "n": b.get("n"), "exited": b.get("exited"), "exit_rate": b.get("exit_rate"), **r})
    return cells


def retention_programs(settings, t, n, limits, out_dir, name) -> dict:
    """Program retensi untuk `n` karyawan Cluster B+C berisiko tertinggi, per blok; `limits` berlaku per blok. Ringkasan dengan
    `program_file` (CSV per karyawan, urut risiko)."""
    from agentic_ds.stages.stage6_analytics import retention_programs as rp

    ids = rp.select_employees(employee_risk_table(t), n)
    blocks = -(-len(ids) // rp.BLOCK_SIZE)
    p = rp.run_program_blocks(f"{name}_programs", ids, rp.prepare_program_config(t.d.table),
                              lambda block, block_name: settings.client(block_name, out_dir, limits), Path(out_dir) / "programs",
                              token_total_limit=limits["max_tokens"] * blocks)
    table = rp.recommendations_frame(p["recommendations"])
    f = Path(out_dir) / "retention_programs.csv"
    table.to_csv(f, index=False)
    return {"program_status": p["status"], "requested": len(ids), "recommended": len(table), "program_file": str(f),
            "program_steps": sum(m.get("steps", 0) for m in p["blocks"]), "program_tokens": p["tokens"], "checker_rejections": p["checker_rejections"],
            "program_guardrail_rejections": p["guardrail_rejections"],
            "program_counts": dict(Counter(table["recommended_retention_program"])) if len(table) else {}}


def retention_analytics(settings, data, request, memory, limits, out_dir, name, n=DEFAULT_SIZES["retention"]):
    """Fase Retention Analytics Agent: model dan rekomendasi sel, lalu program retensi untuk `n` karyawan B+C berisiko tertinggi
    (dilewati bila cluster tidak terbentuk atau ada permintaan HR yang membatasi lingkup)."""
    from agentic_ds.stages.stage6_analytics import retention as an

    goal = an.hr_request_goal(request["cluster"], request.get("phase")) if request else an.GOAL
    t, meta = an.run_agent(name, data, settings.client(name, out_dir, limits), out_dir, goal=goal, request=request, memory=memory,
                           pause=settings.pause, sleep=settings.sleep)
    risk_file, programs = None, {"program_status": "skipped: no clusters" if t.clusters is None else "skipped: HR request"}
    if t.clusters is not None:
        risk_file = Path(out_dir) / "employee_risk_clusters.csv"
        employee_risk_table(t).to_csv(risk_file, index=False)
        if not request:
            programs = retention_programs(settings, t, n, limits, out_dir, name)
    base = _meta(meta)
    base.update(loop_calls=base["calls"], loop_tokens=base["tokens"])      # loop utama saja; sisa batas tanya/revisi HC2 dihitung dari sini
    status = next((x for x in (base["status"], programs["program_status"]) if x != "finished" and not x.startswith("skipped")), "finished")
    base.update(status=status, steps=int(base["steps"] or 0) + programs.pop("program_steps", 0),
                tokens=int(base["tokens"] or 0) + programs.pop("program_tokens", 0))
    return keep_summary({**base, **programs, "models_trained": sorted({k[0] for k in t.results}), "clusters_formed": t.clusters is not None,
                         "cluster_settings": t.cluster_settings, "cluster_features": t.cluster_features,
                         "cluster_model_metrics": t.model_metrics.get(t.cluster_settings["model"]) if t.cluster_settings else None,
                         "model_results": [r["summary"] for r in t.results.values()], "risk_file": str(risk_file) if risk_file else None,
                         "hr_request": request, "recommendations": retention_cells(t), "guardrail_rejections": len(t.rejections),
                         "rejected_recommendations": len(t.rejected_recommendations), "hc2_requests": len(t.hc2_requests),
                         "memory_applied": len(t.memory_log), "observations": list(t.observations)}, t.summary, out_dir, "analytics_retention")
