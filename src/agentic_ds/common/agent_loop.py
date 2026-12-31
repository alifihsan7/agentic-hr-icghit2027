"""Loop agen bersama: model memilih alat, kode menjalankannya, hasilnya masuk riwayat langkah.

Agen berhenti lewat alat `finish` (`is_done`). Jejak tiap panggilan alat ditulis ke `trace_agent_<name>.jsonl`."""
from __future__ import annotations

import functools
import inspect
import json
import time
from pathlib import Path
from typing import Callable, Optional

from agentic_ds.common.llm import AccessDenied, BudgetExceeded, Provider, QuotaExceeded, ServiceUnavailable, Tool
from agentic_ds.common.text import truncate_marked

LOOP_MARKER = "[TRUNCATED: {n} characters in full]"
MAX_SILENT_STEPS = 2


def tolerant(func: Callable) -> Callable:
    """Membuang argumen yang tidak dikenal fungsi (model kadang menambah `reason`) dan melaporkannya di hasil.

    Argumen wajib yang hilang tetap memunculkan TypeError, yang dikembalikan loop ke model sebagai galat."""
    params = inspect.signature(func).parameters
    if any(p.kind is p.VAR_KEYWORD for p in params.values()):
        return func
    known = set(params)

    @functools.wraps(func)
    def wrapper(**kw):
        dropped = sorted(set(kw) - known)
        result = func(**{k: v for k, v in kw.items() if k in known})
        if dropped and isinstance(result, dict):
            result = {**result, "ignored_args": dropped}
        return result
    return wrapper


def _prompt(goal: str, history: list[str], steps_left: int) -> str:
    return (f"GOAL:\n{goal}\n\nStep history (latest at the bottom):\n" + ("\n".join(history) if history else "(none yet)")
            + f"\n\nSteps left: {steps_left}. Choose the next tool, or call `finish`.")


def run_agent_loop(*, name: str, client: Provider, tools: list[Tool], system: str, goal: str, is_done: Callable[[], bool],
                   out_dir, max_steps: int = 30, tool_limit: int = 8, result_limit: int = 4000, history_window: Optional[int] = None,
                   pause: float = 0.0, sleep: Optional[Callable[[float], None]] = None) -> dict:
    """Menjalankan agen sampai `finish`, batas langkah, anggaran habis, atau model dua kali berturut-turut tidak memanggil alat.

    Panggilan alat di atas `tool_limit` per langkah tidak dijalankan. `history_window`: jumlah baris riwayat terakhir yang dikirim.
    Mengembalikan {"status", "steps", "calls", "tokens"}."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trace = out_dir / f"trace_agent_{name}.jsonl"
    trace.unlink(missing_ok=True)
    tools = [Tool(t.name, t.description, t.parameters, tolerant(t.func)) for t in tools]

    def log(row):
        with open(trace, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

    history, status, silent, step = [], "step_limit", 0, 0
    for step in range(1, max_steps + 1):
        if pause:
            (sleep or time.sleep)(pause)
        try:
            shown = history[-history_window:] if history_window else history
            response = client.generate(_prompt(goal, shown, max_steps - step + 1), system=system, tools=tools, label=f"{name}#{step}")
        except (BudgetExceeded, QuotaExceeded, ServiceUnavailable, AccessDenied) as e:
            status = f"stopped: {type(e).__name__}"
            break
        if not response.tool_calls:
            silent += 1
            history.append(f"[{step}] (no tool called) {response.text[:150]}")
            log({"step": step, "tool": None, "args": {}, "result": response.text[:300]})
            if silent >= MAX_SILENT_STEPS:
                status = "stopped: no tool call"
                break
            continue
        silent = 0
        skipped = response.tool_calls[tool_limit:]
        for done in client.run_tools(type(response)(tool_calls=response.tool_calls[:tool_limit]), tools):
            outcome = done["result"] if "result" in done else {"error": done["error"]}
            text = truncate_marked(json.dumps(outcome, ensure_ascii=False, default=str), result_limit, LOOP_MARKER)
            history.append(f"[{step}] {done['name']}({json.dumps(done['args'], ensure_ascii=False, default=str)[:300]}) -> {text}")
            log({"step": step, "tool": done["name"], "args": done["args"], "result": text})
        if skipped:
            names = ", ".join(c["name"] for c in skipped)
            history.append(f"[{step}] WARNING: {len(skipped)} tool calls were NOT run (limit {tool_limit} per step): {names}. "
                           "Call them again in the next step.")
            log({"step": step, "tool": None, "args": {"skipped": len(skipped)}, "result": f"not run: limit {tool_limit} per step"})
        if is_done():
            status = "finished"
            break
    return {"status": status, "steps": step, "calls": client.budget.calls, "tokens": client.budget.tokens}
