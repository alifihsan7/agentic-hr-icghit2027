"""Pengelola alur untuk API web: checkpoint SQLite, daftar alur `ui_runs.jsonl`, dan satu thread latar per alur.

Selama alur berjalan checkpoint masih menunjuk gerbang sebelumnya, jadi kiriman kedua ditolak agar tahap tidak berjalan ganda.
Kunci berlaku dalam satu proses server; jangan menjalankan dua server pada folder keluaran yang sama."""
from __future__ import annotations

import threading
import time
import uuid
from pathlib import Path
from typing import Callable, Optional

from langgraph.types import Command

from agentic_ds.common.memory import append_jsonl, read_jsonl
from agentic_ds.orchestrator import agents as ag
from agentic_ds.orchestrator.graph import build_graph, make_checkpointer

CHECKPOINT_FILE, RUNS_FILE = "orchestrator_checkpoints.sqlite", "ui_runs.jsonl"


def saved_runs(output_dir) -> list[dict]:
    """Alur yang pernah dimulai dari antarmuka, terbaru di atas."""
    return read_jsonl(Path(output_dir) / RUNS_FILE)[::-1]


def find_run(output_dir, thread: str) -> Optional[dict]:
    return next((r for r in saved_runs(output_dir) if r["thread"] == thread), None)


def run_folder(output_dir, thread: str) -> Path:
    return Path(output_dir) / thread


def model_calls(output_dir, thread: str) -> int:
    """Jumlah panggilan model yang tercatat di jejak alur ini sejauh ini."""
    folder = run_folder(output_dir, thread)
    if not folder.is_dir():
        return 0
    total = 0
    for f in folder.rglob("trace_llm_*.jsonl"):
        with open(f, encoding="utf-8") as h:
            total += sum(1 for line in h if line.strip())
    return total


class RunManager:
    """`client_factory`: pembuat klien model per agen (uji memakai klien palsu); None = klien model dari .env."""

    def __init__(self, client_factory: Optional[Callable] = None):
        self.client_factory = client_factory
        self._checkpointers: dict = {}
        self._lock = threading.Lock()
        self.workers: dict = {}                          # thread_id -> {"worker", "started", "error"}
        self.asking: set = set()                         # alur yang sedang menjawab pertanyaan HC2

    def settings_for(self, agents: list):
        """AgentSettings untuk agen yang dipilih; None bila tanpa agen. Galat penyedia (mis. .env belum diisi) diteruskan."""
        if not agents:
            return None
        factory = self.client_factory
        if factory is None:
            from agentic_ds.common.llm import model_settings

            factory = ag.real_client_factory(*model_settings())
        return ag.AgentSettings(client_factory=factory)

    def provider_problem(self, agents: list) -> Optional[str]:
        try:
            self.settings_for(agents)
        except RuntimeError as e:
            return (f"Penyedia model belum siap: {e}. Isi .env di akar repositori (LLM_BASE_URL, LLM_API_KEY, LLM_MODEL).")
        return None

    def _graph(self, output_dir, agents: list):
        path = str(Path(output_dir) / CHECKPOINT_FILE)
        with self._lock:
            if path not in self._checkpointers:
                self._checkpointers[path] = make_checkpointer(path)
        return build_graph(self.settings_for(agents), checkpointer=self._checkpointers[path])

    def running(self, thread: str) -> bool:
        w = self.workers.get(thread)
        return bool(w) and w["worker"].is_alive()

    def _launch(self, output_dir, thread: str, agents: list, payload) -> bool:
        """Menjalankan graf di thread latar; False bila alur ini masih berjalan (kiriman ganda ditolak)."""
        graph = self._graph(output_dir, agents)
        config = {"configurable": {"thread_id": thread}}
        with self._lock:
            if self.running(thread) or thread in self.asking:
                return False
            entry = {"started": time.strftime("%H:%M:%S"), "error": None}

            def work():
                try:
                    graph.invoke(payload, config=config)
                except Exception as e:                                  # noqa: BLE001  galat ditampilkan di halaman
                    entry["error"] = f"{type(e).__name__}: {e}"[:600]
            entry["worker"] = threading.Thread(target=work, name=f"orchestrator-{thread}", daemon=True)
            self.workers[thread] = entry
            entry["worker"].start()
        return True

    def start(self, values: dict) -> str:
        """Memulai alur baru di latar sampai gerbang pertama; mengembalikan id thread."""
        thread = f"ui_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:4]}"
        out = Path(values["output_dir"])
        out.mkdir(parents=True, exist_ok=True)
        append_jsonl(out / RUNS_FILE, {"thread": thread, "date": time.strftime("%Y-%m-%d %H:%M"), "mode": values.get("mode"),
                                       "agents": values.get("agents") or [], "hc_kind": values.get("hc_kind"),
                                       "cost_gates": bool(values.get("cost_gates"))})
        payload = {**values, "cost_gates": bool(values.get("cost_gates")), "output_dir": str(run_folder(out, thread))}
        self._launch(out, thread, list(values.get("agents") or []), payload)
        return thread

    def resume(self, output_dir, thread: str, agents: list, answer: dict) -> bool:
        return self._launch(output_dir, thread, agents, Command(resume=answer))

    def retry(self, output_dir, thread: str, agents: list) -> bool:
        """Mengulang node yang berhenti karena galat dari checkpoint terakhir; node yang sudah selesai tidak diulang."""
        return self._launch(output_dir, thread, agents, None)

    def ask(self, output_dir, thread: str, agents: list, analysis: str, question: str, kind: str = "question") -> dict:
        """Satu pertanyaan ke agen Analytics di gerbang HC2; ditolak bila alur berjalan atau pertanyaan lain sedang dijawab.
        ValueError membawa alasan penolakan untuk ditampilkan."""
        from agentic_ds.orchestrator import questions as qs

        with self._lock:
            if self.running(thread) or thread in self.asking:
                raise ValueError("Alur ini sedang berjalan atau sedang menjawab pertanyaan lain.")
            self.asking.add(thread)
        try:
            values, gate, _ = self.snapshot(output_dir, thread)
            if not gate or gate.get("point") != "HC2":
                raise ValueError("Pertanyaan hanya dapat diajukan saat alur menunggu di gerbang HC2.")
            return qs.ask(values, analysis, question, self.settings_for(["analytics"]), kind=kind)
        finally:
            self.asking.discard(thread)

    def join(self, thread: str, timeout: float = 120) -> bool:
        """Menunggu alur latar berhenti di gerbang berikutnya (dipakai uji). True bila sudah berhenti."""
        w = self.workers.get(thread)
        if w:
            w["worker"].join(timeout)
        return not self.running(thread)

    def snapshot(self, output_dir, thread: str):
        """(values, gate, next_nodes); gate = isi interrupt yang menunggu atau None."""
        snap = self._graph(output_dir, []).get_state({"configurable": {"thread_id": thread}})
        gate = next((t.interrupts[0].value for t in snap.tasks if t.interrupts), None)
        return dict(snap.values or {}), gate, tuple(snap.next or ())
