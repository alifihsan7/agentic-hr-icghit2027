"""Tahap 6: satu Analytics Agent dengan fase `retention` dan `development` yang membaca Knowledge Graph yang sama.

Modul ini menetapkan urutan fase dan menggabungkan hasilnya; kegagalan satu fase tidak menghapus hasil fase lain."""
from __future__ import annotations

PHASES = ("retention", "development")
FAILED = "failed"                          # status hasil agen yang galat (orkestrator `run_safely`)


def phase_result(results: dict, analysis: str):
    """Hasil satu fase Analytics Agent dari `agent_results`, atau None bila fase itu tidak berjalan."""
    return ((results or {}).get("analytics") or {}).get("phases", {}).get(analysis)


def combine_phases(phases: dict) -> dict:
    """Ringkasan Analytics Agent dari hasil tiap fase: status gagal bila ada fase gagal, selain itu status fase pertama yang tidak
    selesai; langkah, panggilan, token, dan penerapan memori dijumlah. Hasil tiap fase tetap utuh di `phases`."""
    statuses = [r["status"] for r in phases.values()]
    status = FAILED if FAILED in statuses else next((s for s in statuses if s != "finished"), "finished")
    total = lambda k: sum(int(r.get(k) or 0) for r in phases.values())
    applied = [r["memory_applied"] for r in phases.values() if r.get("memory_applied") is not None]
    return {"agent": "analytics", "status": status, "steps": total("steps"), "calls": total("calls"), "tokens": total("tokens"),
            "memory_applied": sum(applied) if applied else None, "observations": [i for r in phases.values() for i in r.get("observations") or []],
            "phases": phases}
