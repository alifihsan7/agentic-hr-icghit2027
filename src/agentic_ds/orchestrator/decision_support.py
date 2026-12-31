"""Decision Support (proposal 3.2.8): sesudah Insight, HR manager menilai tiap rekomendasi sistem (diterapkan, diubah, ditolak) dan
menetapkan tindakan konkret lewat catatan.

Bukan gerbang Human Cooperate: alur tidak menunggu, dan berkas hasil tahap 6 tidak diubah. Keputusan disimpan di log JSONL per
alur; status tinjauan (`review_status`) dihitung dari log, dengan baris terbaru per rekomendasi yang berlaku."""
from __future__ import annotations

import re
import time
from pathlib import Path

import pandas as pd

from agentic_ds.common.memory import append_jsonl, read_jsonl
from agentic_ds.orchestrator.insight import build_insight, risk_employees

LOG_FILE = "decision_support.jsonl"
DECISIONS = {"applied": "diterapkan", "modified": "diubah", "rejected": "ditolak"}
NOTE_REQUIRED = ("modified", "rejected")
NOT_REVIEWED = "not_reviewed"
NOTE_LIMIT = 2000
KINDS = {"retention_cell": "Retention per sel", "retention_employee": "Retention per karyawan berisiko",
         "development_position": "Development per posisi", "development_individual": "Development per individu"}
EXPORT_COLUMNS = ["kind", "subject", "title", "program", "action", "review_status", "note", "by", "id", "time", "hc2_id"]


def phase_text(phase) -> str:
    """`phase_2_6-30` -> "Masa kerja 6-30 tahun"; nilai lain apa adanya."""
    m = re.fullmatch(r"phase_\d+_(\d+)-(\d+)", str(phase))
    return f"Masa kerja {m[1]}-{m[2]} tahun" if m else str(phase)


def _actions(unit: dict) -> str:
    return " | ".join(x.get("action") or "" for x in unit.get("recommendations") or [] if isinstance(x, dict))


def units(values: dict) -> list[dict]:
    """Rekomendasi yang dinilai HR manager: {key, kind, subject, title, program, action}; kosong bila Insight belum tersedia
    (HC2 belum setuju). Kunci tetap antar-tampilan, jadi keputusan bisa dicocokkan kembali."""
    insight = build_insight(values)                      # tanpa bagian retention dan development sebelum HC2 lolos
    out = []
    retention, development = insight.get("retention") or {}, insight.get("development") or {}
    for c in retention.get("cells") or []:
        subject = f"{c.get('phase')}|{c.get('cluster')}"
        out.append({"key": f"retention_cell:{subject}", "kind": "retention_cell", "subject": subject,
                    "title": f"{phase_text(c.get('phase'))} · Kelompok {c.get('cluster')}", "program": None, "action": _actions(c)})
    if retention.get("available"):
        for r in risk_employees(values):
            main, support = r.get("recommended_retention_program"), r.get("supporting_program")
            out.append({"key": f"retention_employee:{r['EmployeeNumber']}", "kind": "retention_employee", "subject": str(r["EmployeeNumber"]),
                        "title": f"Karyawan {r['EmployeeNumber']} (peringkat risiko {r.get('rank')}, Kelompok {r.get('cluster')})",
                        "program": " + ".join(p for p in (main, support) if p), "action": r.get("retention_focus") or ""})
    for level, kind in (("position", "development_position"), ("individual", "development_individual")):
        for u in development.get(level) or []:
            subject = str(u.get("subject"))
            title = subject.replace("|", " · ") if level == "position" else f"Karyawan {subject}"
            program = " + ".join(p for p in (u.get("program"), u.get("supporting_program")) if p) or None
            out.append({"key": f"{kind}:{subject}", "kind": kind, "subject": subject, "title": title, "program": program, "action": _actions(u)})
    return out


class DecisionSupportLog:
    """Log keputusan HR manager satu alur. Baris tidak pernah ditimpa; keputusan baru untuk rekomendasi yang sama menggantikan yang lama
    saat dibaca."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def all(self) -> list[dict]:
        return read_jsonl(self.path)

    def latest(self) -> dict:
        out = {}
        for row in self.all():
            out[row["key"]] = row
        return out

    def record(self, values: dict, key: str, decision: str, note: str = "", by: str = "") -> dict:
        problem = check(values, key, decision, note)
        if problem:
            return {"accepted": False, "reason": problem}
        rows = self.all()
        hc2 = ((values.get("decisions") or {}).get("HC2") or {})
        entry = {"id": f"DS-{len(rows) + 1:03d}", "time": time.strftime("%Y-%m-%d %H:%M:%S"), "key": key, "decision": decision,
                 "note": note.strip(), "by": by.strip(), "hc2_id": hc2.get("id"), "kind": values.get("hc_kind") or "runtime"}
        self.path.parent.mkdir(parents=True, exist_ok=True)                # alur dari CLI tidak membuat folder per thread
        append_jsonl(self.path, entry)
        return {"accepted": True, "id": entry["id"]}


def check(values: dict, key: str, decision: str, note: str) -> str | None:
    """None bila keputusan sah: rekomendasi ada pada alur ini, keputusan dikenal, catatan wajib untuk diubah dan ditolak."""
    if decision not in DECISIONS:
        return f"keputusan harus salah satu dari {list(DECISIONS)}"
    if key not in {u["key"] for u in units(values)}:
        return f"rekomendasi {key} tidak ada pada alur ini, atau Insight belum tersedia"
    if decision in NOTE_REQUIRED and not str(note or "").strip():
        return f"catatan wajib untuk keputusan '{DECISIONS[decision]}': tulis tindakan konkret yang dipakai atau alasan menolak"
    if len(str(note or "")) > NOTE_LIMIT:
        return f"catatan paling panjang {NOTE_LIMIT} karakter"
    return None


def review_table(values: dict, log: DecisionSupportLog) -> list[dict]:
    """Semua rekomendasi dengan status tinjauannya; `review_status` = keputusan terbaru, atau not_reviewed."""
    latest = log.latest()
    rows = []
    for u in units(values):
        d = latest.get(u["key"]) or {}
        rows.append({**u, "review_status": d.get("decision", NOT_REVIEWED), "note": d.get("note", ""), "by": d.get("by", ""),
                     "id": d.get("id"), "time": d.get("time"), "hc2_id": d.get("hc2_id")})
    return rows


def summary(rows: list[dict]) -> dict:
    out = {}
    for kind in KINDS:
        part = [r for r in rows if r["kind"] == kind]
        out[kind] = {"total": len(part), **{s: sum(r["review_status"] == s for r in part) for s in (*DECISIONS, NOT_REVIEWED)}}
    return out


def export_frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["key", *EXPORT_COLUMNS])[EXPORT_COLUMNS]
