"""Memori agen Level 3 (Shao et al. 2025): keputusan manusia yang dibaca agen pada putaran berikutnya.

Entri mengikat hanya ditulis manusia dan harus lolos `check` tahapnya (hanya memperketat pilihan lunak). Observasi agen berstatus
`unverified` dan tidak pernah diterapkan. Berkas hanya ditambah; pencabutan ditulis sebagai baris baru."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Callable, Optional

BINDING_AUTHORS = ("human", "simulated_experiment")
MIN_PHRASE_WORDS, MIN_PHRASE_CHARS = 3, 12        # frasa terlarang harus spesifik, bukan kata tunggal yang menolak hampir semua teks


def read_jsonl(path) -> list[dict]:
    path = Path(path)
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_jsonl(path, row: dict):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def normalize(text) -> str:
    """Huruf kecil, tanda baca menjadi spasi, spasi dirapatkan."""
    return " ".join(re.sub(r"[^\w\s]", " ", str(text).lower()).split())


def phrase_is_specific(phrase) -> bool:
    p = normalize(phrase) if isinstance(phrase, str) else ""
    return len(p) >= MIN_PHRASE_CHARS and len(p.split()) >= MIN_PHRASE_WORDS


class Memory:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def entries(self) -> list[dict]:
        """Semua baris apa adanya, termasuk baris pencabutan."""
        return read_jsonl(self.path)

    def _latest(self) -> dict[str, dict]:
        merged: dict[str, dict] = {}
        for e in self.entries():
            merged[e["id"]] = {**merged.get(e["id"], {}), **e}
        return merged

    def active(self, agent: Optional[str] = None, dataset: Optional[str] = None) -> list[dict]:
        return sorted((e for e in self._latest().values()
                       if e.get("entry_type") == "decision" and e.get("status") == "active"
                       and (agent is None or e.get("agent") == agent) and (dataset is None or e.get("dataset") == dataset)),
                      key=lambda e: e["id"])

    def rules(self, agent: str, dataset: str, kind: str) -> list[dict]:
        """Entri aktif dengan `rule.kind` tertentu, urut id (entri terbaru terakhir)."""
        return [e for e in self.active(agent, dataset) if e["rule"].get("kind") == kind]

    def context_text(self, agent: str, dataset: str) -> str:
        """Keputusan aktif untuk disisipkan ke tujuan agen; observasi tidak pernah ikut."""
        return "\n".join(f"- [{e['id']}] {e['category']}, rule {json.dumps(e['rule'], ensure_ascii=False)}: {e['description']} "
                         f"Decision: {e['decision']}. Reason: {e['reason']}" for e in self.active(agent, dataset))

    def _new_id(self) -> str:
        return f"M-{len({e['id'] for e in self.entries()}) + 1:03d}"

    def write(self, *, agent: str, dataset: str, category: str, rule: dict, description: str, decision: str, reason: str,
              author: str, check: Callable[[dict], Optional[str]], hc_source: Optional[str] = None) -> dict:
        """Menulis keputusan bila penulis mengikat dan `check(entry)` tidak mengembalikan alasan penolakan."""
        if author not in BINDING_AUTHORS:
            return {"accepted": False, "reason": f"author '{author}' may not write binding entries (only {list(BINDING_AUTHORS)})"}
        if not isinstance(rule, dict) or not rule.get("kind"):
            return {"accepted": False, "reason": "rule must be an object with a 'kind'"}
        entry = {"id": self._new_id(), "entry_type": "decision", "agent": agent, "dataset": dataset, "category": category,
                 "rule": rule, "description": description, "decision": decision, "reason": reason, "author": author,
                 "date": time.strftime("%Y-%m-%d"), "status": "active"}
        if hc_source:
            entry["hc_source"] = hc_source
        rejection = check(entry)
        if rejection:
            return {"accepted": False, "reason": rejection}
        append_jsonl(self.path, entry)
        return {"accepted": True, "id": entry["id"]}

    def revoke(self, entry_id: str, reason: str, author: str) -> dict:
        if author not in BINDING_AUTHORS:
            return {"revoked": False, "reason": "only a human may revoke"}
        if entry_id not in self._latest():
            return {"revoked": False, "reason": "id not found"}
        append_jsonl(self.path, {"id": entry_id, "status": "revoked", "revoke_reason": reason, "revoke_date": time.strftime("%Y-%m-%d")})
        return {"revoked": True}

    def observations(self) -> list[dict]:
        """Observasi agen (`unverified`, tidak mengikat), urut id."""
        return [e for e in self._latest().values() if e.get("entry_type") == "observation"]

    def record_observation(self, *, agent: str, dataset: str, text: str) -> dict:
        row = {"id": self._new_id(), "entry_type": "observation", "agent": agent, "dataset": dataset, "text": text[:500],
               "status": "unverified", "date": time.strftime("%Y-%m-%d")}
        append_jsonl(self.path, row)
        return {"recorded": True, "id": row["id"]}
