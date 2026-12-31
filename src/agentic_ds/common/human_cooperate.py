"""Log keputusan Human Cooperate (HC1 = validasi data, HC2 = arah analisis): satu baris JSONL per keputusan manusia.

Agen tidak pernah mencatat keputusan."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

from agentic_ds.common.memory import BINDING_AUTHORS, append_jsonl, read_jsonl

POINTS = ("HC1", "HC2")
# approve: lanjut apa adanya; revise: manusia memperbaiki sendiri lalu lanjut; rework: agen memperbaiki sesuai catatan lalu
# kembali ke gerbang yang sama. Gerbang yang belum dijawab tetap menunggu.
DECISIONS = ("approve", "revise", "rework")
DECISION_LABELS = {"approve": "setuju", "revise": "setuju dengan koreksi", "rework": "koreksi"}
REASON_REQUIRED = ("revise", "rework")
# runtime: saat alur utuh berjalan; manual_test: tinjauan keluaran agen di luar alur utuh;
# design_calibration: aturan yang ditetapkan peneliti saat membangun sistem
KINDS = ("runtime", "manual_test", "design_calibration")


class DecisionLog:
    """Baris dengan id sama digabung; baris terbaru menang."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def all(self) -> list[dict]:
        merged: dict = {}
        for row in read_jsonl(self.path):
            merged[row["id"]] = {**merged.get(row["id"], {}), **row}
        return sorted(merged.values(), key=lambda e: e["id"])

    def get(self, entry_id: str) -> Optional[dict]:
        return next((e for e in self.all() if e["id"] == entry_id), None)

    def _new_id(self, point: str) -> str:
        numbers = [int(e["id"].split("-")[1]) for e in self.all() if e["id"].startswith(point + "-")]
        return f"{point}-{max(numbers, default=0) + 1:03d}"

    def record(self, *, point: str, dataset: str, subject: str, finding: str, decision: str, reason: str, kind: str,
               impact: str = "", author: str = "human", source: str = "notebook") -> dict:
        if author not in BINDING_AUTHORS:
            return {"accepted": False, "reason": f"author '{author}' may not record Human Cooperate decisions (only {list(BINDING_AUTHORS)})"}
        for name, value, allowed in (("point", point, POINTS), ("decision", decision, DECISIONS), ("kind", kind, KINDS)):
            if value not in allowed:
                return {"accepted": False, "reason": f"{name} must be one of {list(allowed)}"}
        required = [("dataset", dataset), ("subject", subject), ("finding", finding)]
        if decision in REASON_REQUIRED:
            required.append(("reason", reason))
        for name, value in required:
            if not str(value).strip():
                return {"accepted": False, "reason": f"'{name}' is required" + (f" for {decision}" if name == "reason" else "")}
        entry = {"id": self._new_id(point), "point": point, "date": time.strftime("%Y-%m-%d"), "dataset": dataset, "subject": subject,
                 "finding": finding, "decision": decision, "reason": reason, "impact": impact, "author": author, "source": source,
                 "kind": kind}
        append_jsonl(self.path, entry)
        return {"accepted": True, "id": entry["id"]}
