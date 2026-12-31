"""Langkah Feedback Loop: menampilkan bagaimana keputusan Human Cooperate alur ini kembali ke agen lewat memori Level 3. Hanya membaca.

Entri dari HC2 berlaku pada alur berikutnya; entri dari HC1 pada putaran Enrichment berikutnya bila HC1 meminta koreksi, selain itu
pada alur berikutnya. Observasi agen alur ini dikenali lewat id di hasil agen, karena berkas memori dipakai bersama banyak alur."""
from __future__ import annotations

from pathlib import Path

from agentic_ds.common.human_cooperate import DecisionLog
from agentic_ds.common.memory import Memory
from agentic_ds.orchestrator.agents import FAILED


def _decisions(hc_ids: list, hc_log) -> list:
    log = DecisionLog(hc_log) if hc_log and Path(hc_log).is_file() else None
    rows = []
    for i in hc_ids:
        e = (log.get(i) if log else None) or {}
        rows.append({"id": i, "point": e.get("point", i.split("-")[0]), "decision": e.get("decision"), "kind": e.get("kind"),
                     "reason": e.get("reason") if log else "catatan Human Cooperate tidak ditemukan"})
    return rows


def _applied(agent_results: dict) -> list:
    """Satu baris per agen yang berjalan; `applied` kosong bila agen tidak punya memori atau gagal sebelum mencatatnya."""
    rows = []
    for name, r in agent_results.items():                                # hasil agen selalu dict (run_safely)
        n = r.get("memory_applied")
        note = ("" if n is not None else "agen gagal; penerapan memori tidak tercatat" if r.get("status") == FAILED
                else "agen ini tidak memakai memori Level 3")
        rows.append({"agent": name, "applied": n, "note": note})
    return rows


def _observation_ids(agent_results: dict) -> set:
    return {i for r in agent_results.values() for i in (r.get("observations") or [])}


def build_feedback(values: dict | None) -> dict:
    """{available, reason?, decisions, memory_on, entries, from_this_run, written, revoked, applied, observations}."""
    values = values or {}
    hc_ids = list(values.get("hc_ids") or [])
    if not hc_ids:
        return {"available": False, "reason": "Alur belum melewati gerbang Human Cooperate, jadi belum ada keputusan yang dapat kembali ke agen."}
    path = values.get("memory_path")
    entries, observations = [], []
    ours = _observation_ids(values.get("agent_results") or {})
    if path:
        entries = [{"id": e["id"], "agent": e["agent"], "dataset": e["dataset"], "category": e["category"], "rule": e["rule"],
                    "description": e["description"], "hc_source": e.get("hc_source"), "date": e.get("date"),
                    "from_this_run": e.get("hc_source") in hc_ids} for e in Memory(path).active()]
        observations = [{"id": e["id"], "agent": e["agent"], "dataset": e["dataset"], "text": e["text"], "status": e["status"], "date": e.get("date"),
                         "from_this_run": e["id"] in ours} for e in Memory(path).observations()]
    return {"available": True, "decisions": _decisions(hc_ids, values.get("hc_log")), "memory_on": bool(path), "entries": entries,
            "from_this_run": sum(e["from_this_run"] for e in entries), "written": list(values.get("memory_written") or []),
            "revoked": list(values.get("memory_revoked") or []), "applied": _applied(values.get("agent_results") or {}),
            "observations": observations}
