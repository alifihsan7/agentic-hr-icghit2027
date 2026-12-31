"""Gerbang `interrupt()` LangGraph: HC1 (sesudah Validation), HC2 (sesudah Analytics), dan gerbang biaya (bukan keputusan HC).

`rework` di HC1 dibatasi `max_rounds`; di HC2 dibatasi sisa batas agen Analytics. Jawaban HC1/HC2 boleh menulis atau mencabut
entri memori Level 3. Jawaban tidak sah dikembalikan bersama `error`; agen tidak pernah mengisi jawaban gerbang."""
from __future__ import annotations

from typing import Callable, Optional

from langgraph.types import interrupt

from agentic_ds.common.human_cooperate import DECISION_LABELS, DECISIONS, REASON_REQUIRED

MAX_RETRIES = 5
MAX_MEMORY_ENTRIES = 10
PASSING = ("approve", "revise")
MEMORY_AGENTS = {"HC1": ("validation",), "HC2": ("kt", "analytics")}
# nilai kunci `dataset` di memori = fase analisis; Validation dan KT hanya membaca "retention" (tahap bersama)
MEMORY_DATASETS = {"validation": ("retention",), "kt": ("retention",), "analytics": ("retention", "development")}
MEMORY_DECISIONS = ("accepted", "rejected")
REWORK_NOTE_LIMIT = 1000                # catatan koreksi masuk ke tujuan agen; di HC2 menjadi permintaan revisi (sama dengan `questions.QUESTION_LIMIT`)
# Keterangan singkat tiap pilihan, dibaca UI web dan CLI.
DECISION_HELP = {
    "HC1": {"approve": "Lanjut dengan semua fitur dan konteks.", "revise": "Lanjut dengan pilihanmu, agen tidak diulang.",
            "rework": "Agen Enrichment memperbaiki sesuai catatan, lalu kembali ke HC1."},
    "HC2": {"approve": "Selesai dan Insight ditampilkan.", "revise": "Selesai dengan catatan dan revisi pilihanmu, lalu Insight ditampilkan.",
            "rework": "Agen Analytics merevisi sesuai catatan, lalu kembali ke HC2."},
}
# Mengapa `rework` tidak tersedia. HC1 dibatasi putaran Enrichment (`max_rounds`); HC2 dibatasi sisa batas agen Analytics per fase.
REWORK_CLOSED = {"rounds": "Batas putaran tercapai.", "locked": "Data terkunci, Enrichment tidak dijalankan.",
                 "budget": "Sisa batas agen habis.", "not_run": "Agen Analytics tidak dijalankan."}
WAITING_NOTE = "Belum siap? Biarkan gerbang terbuka."


def gate_options(point: str, rework_closed: Optional[str] = None) -> list[dict]:
    """Pilihan keputusan untuk ditampilkan: label, keterangan, dan apakah dapat dipilih. `rework_closed`: kunci REWORK_CLOSED
    bila `rework` tidak tersedia (None = tersedia)."""
    return [{"decision": d, "label": DECISION_LABELS[d], "help": DECISION_HELP[point][d], "available": d != "rework" or rework_closed is None,
             **({"note": REWORK_CLOSED[rework_closed]} if d == "rework" and rework_closed else {})} for d in DECISIONS]


def ask(payload: dict, check: Callable[[object], Optional[str]]):
    """Berhenti sampai jawaban lolos `check`; jawaban salah dikirim balik dengan pesan galat."""
    shown = payload
    for _ in range(MAX_RETRIES):
        answer = interrupt(shown)
        error = check(answer)
        if error is None:
            return answer
        shown = {**payload, "error": error}
    raise ValueError(f"gate {payload.get('point')}: no valid answer after {MAX_RETRIES} attempts")


def _memory_problem(point: str, entries) -> Optional[str]:
    if not isinstance(entries, list) or len(entries) > MAX_MEMORY_ENTRIES:
        return f"memory must be a list of at most {MAX_MEMORY_ENTRIES} entries"
    for i, e in enumerate(entries, 1):
        if not isinstance(e, dict) or e.get("agent") not in MEMORY_AGENTS[point] or e.get("dataset") not in MEMORY_DATASETS[e["agent"]] \
                or not isinstance(e.get("rule"), dict) or not e.get("category") or not str(e.get("description", "")).strip() \
                or e.get("decision") not in MEMORY_DECISIONS:
            return (f"memory entry {i}: needs agent ({'/'.join(MEMORY_AGENTS[point])} at {point}), dataset ({'; '.join(f'{a}: ' + '/'.join(MEMORY_DATASETS[a]) for a in MEMORY_AGENTS[point])}), "
                    f"category, rule (object), description, and decision ({'/'.join(MEMORY_DECISIONS)})")
    return None


def _revoke_problem(entries) -> Optional[str]:
    if not isinstance(entries, list) or len(entries) > MAX_MEMORY_ENTRIES:
        return f"memory_revoke must be a list of at most {MAX_MEMORY_ENTRIES} entries"
    for i, e in enumerate(entries, 1):
        if not isinstance(e, dict) or not str(e.get("id", "")).strip() or not str(e.get("reason", "")).strip():
            return f"memory_revoke entry {i}: needs id and reason"
    return None


def hc_check(point: str, feature_names=(), revision_check: Optional[Callable] = None, context_pairs=(), rework_allowed: bool = False,
             phases=()) -> Callable[[object], Optional[str]]:
    """`context_pairs`: kunci "Departemen|Jabatan" yang dapat ditolak di HC1; `revision_check(ids)`: pemeriksa revisi pilihan HC2
    (None = tidak ada); `phases`: fase Analytics yang dapat direvisi agen pada `rework` HC2."""
    def check(answer) -> Optional[str]:
        if not isinstance(answer, dict):
            return "the answer must be an object with decision and reason"
        decision = answer.get("decision")
        if decision not in DECISIONS:
            return f"decision must be one of {list(DECISIONS)}"
        if decision in REASON_REQUIRED and not str(answer.get("reason") or "").strip():
            return f"reason is required for {'/'.join(REASON_REQUIRED)} (optional for approve)"
        if decision == "rework":
            if not rework_allowed:
                return "rework is not available here; choose approve or revise"
            if len(str(answer["reason"])) > REWORK_NOTE_LIMIT:
                return f"the rework note may be at most {REWORK_NOTE_LIMIT} characters"
        if answer.get("phases") is not None:
            if point != "HC2" or decision != "rework":
                return "phases can only be given at HC2 with decision rework"
            if not isinstance(answer["phases"], list) or not answer["phases"] or not set(answer["phases"]) <= set(phases):
                return f"phases must list at least one phase to revise, chosen from {list(phases)}"
        if point == "HC1" and decision == "approve":
            if answer.get("features") is not None and set(answer["features"] if isinstance(answer["features"], list) else []) != set(feature_names):
                return "approve keeps every proposed feature; choose revise to select features"
            if answer.get("context_rejected"):
                return "approve keeps all context; choose revise to reject context pairs"
        if point == "HC1" and decision == "revise" and feature_names:
            chosen = answer.get("features")
            if not isinstance(chosen, list) or not set(chosen) <= set(feature_names):
                return f"features must list the approved feature names (may be empty), chosen from {sorted(feature_names)}"
        if answer.get("context_rejected"):
            rejected = answer["context_rejected"]
            if point != "HC1" or decision != "revise":
                return "context_rejected can only be given at HC1 with decision revise"
            if not isinstance(rejected, list) or not set(rejected) <= set(context_pairs):
                return f"context_rejected must list pairs from the context table: {sorted(context_pairs)}"
        if answer.get("revisions"):
            if point != "HC2" or revision_check is None:
                return "revisions can only be chosen at HC2 after a revision request"
            if decision != "revise":
                return "revisions can only be chosen with decision revise"
            error = revision_check(answer["revisions"])
            if error:
                return error
        for key, problem in (("memory", lambda v: _memory_problem(point, v)), ("memory_revoke", _revoke_problem)):
            if answer.get(key) is not None:
                error = problem(answer[key])
                if error:
                    return error
        return None
    return check


def cost_check(stage_agents, size_keys) -> Callable[[object], Optional[str]]:
    def check(answer) -> Optional[str]:
        if not isinstance(answer, dict) or not isinstance(answer.get("approve"), bool):
            return "the answer must be an object with approve (true/false)"
        if not answer["approve"] and not str(answer.get("reason") or "").strip():
            return "reason is required when the cost is not approved"
        for agent, limits in (answer.get("limits") or {}).items():
            if agent not in stage_agents:
                return f"limits for unknown agent '{agent}'; this stage runs {sorted(stage_agents)}"
            if not isinstance(limits, dict) or set(limits) - {"max_calls", "max_tokens"} or not all(
                    isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in limits.values()):
                return f"limits[{agent}] may only hold max_calls and max_tokens as positive integers"
        for key, value in (answer.get("sizes") or {}).items():
            if key not in size_keys:
                return f"size '{key}' does not apply to this stage"
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                return f"sizes[{key}] must be a positive integer"
        return None
    return check
