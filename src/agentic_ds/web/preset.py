"""Isian awal form mulai dari berkas JSON (`AGENTIC_DS_FORM_PRESET`); manusia tetap dapat mengubah semuanya, dan gerbang tetap
diputuskan di halaman. `agent_limits` menimpa batas awal untuk agen tertentu."""
from __future__ import annotations

import json
import os
from pathlib import Path

from agentic_ds.orchestrator import agents as ag

ENV = "AGENTIC_DS_FORM_PRESET"
KEYS = {"output_dir": str, "mode": str, "matches_file": str, "hc_log": str, "hc_kind": str, "max_rounds": int, "agents": list, "cost_gates": bool,
        "max_calls": int, "max_tokens": int, "agent_limits": dict, "sizes": dict,
        "memory": bool, "memory_path": str}


def check(preset: dict) -> list[str]:
    """Masalah isi preset (kosong = sah)."""
    if not isinstance(preset, dict):
        return ["the preset must be a JSON object"]
    problems = [f"unknown key: {k}" for k in preset if k not in KEYS]
    problems += [f"{k} must be {t.__name__}" for k, t in KEYS.items()
                 if k in preset and (not isinstance(preset[k], t) or (t is int and isinstance(preset[k], bool)))]          # true bukan bilangan
    if isinstance(preset.get("agents"), list):
        problems += [f"unknown agent: {a}" for a in preset["agents"] if a not in ag.AGENTS]
    if isinstance(preset.get("agent_limits"), dict):
        for a, lim in preset["agent_limits"].items():
            if a not in ag.AGENTS:
                problems.append(f"unknown agent in agent_limits: {a}")
            elif not isinstance(lim, dict) or set(lim) != {"max_calls", "max_tokens"} or not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in lim.values()):
                problems.append(f"agent_limits.{a} must be {{max_calls, max_tokens}} with positive integers")
    if isinstance(preset.get("sizes"), dict):
        problems += [f"unknown size: {k}" for k in preset["sizes"] if k not in ag.DEFAULT_SIZES]
    return problems


def load(path: str | None = None) -> tuple[dict, list[str]]:
    """(preset, masalah). Tanpa jalur (dan tanpa variabel lingkungan) preset kosong; preset bermasalah tidak dipakai sama sekali."""
    path = path or os.environ.get(ENV)
    if not path:
        return {}, []
    try:
        preset = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return {}, [f"cannot read {path}: {e}"]
    problems = check(preset)
    return ({} if problems else preset), problems


def limits(preset: dict, agents: list, max_calls: int, max_tokens: int) -> dict:
    """Batas per agen: nilai form, ditimpa `agent_limits` preset untuk agen yang dipilih."""
    return {a: dict((preset.get("agent_limits") or {}).get(a) or {"max_calls": max_calls, "max_tokens": max_tokens}) for a in agents}
