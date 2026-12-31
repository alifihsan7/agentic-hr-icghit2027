"""Penguncian data sesudah HC1 ke `<output>/locked/<thread>/` (tidak pernah ditimpa) dan pemeriksaannya untuk alur from_locked.

Orkestrator tidak menulis ke `data/manifests`; data menjadi resmi bila peneliti memindahkannya sendiri."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import pandas as pd

from agentic_ds.common.locked_files import csv_bytes, write_once

DATA_FILE, SPEC_FILE, CONTEXT_FILE, MANIFEST_FILE = "enriched.csv", "feature_spec.json", "external_context.json", "manifest.json"
NAME = "main_dataset_enriched"
MATCH, HASH_MISMATCH, MISSING = "match", "hash_mismatch", "missing"


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _entry(name: str, content: bytes, df: pd.DataFrame = None) -> dict:
    e = {"path": name, "sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content)}
    if df is not None:
        e.update(rows=int(len(df)), columns=int(df.shape[1]))
    return e


def lock(folder, df: pd.DataFrame, *, hc: dict, thread: str, round_: int, derived_from: dict, checks: dict, feature_spec: list = None,
         context: dict = None) -> dict:
    """Menulis CSV, spesifikasi fitur, tabel konteks (bila ada), lalu manifest. `hc`: {"id", "decision", "reason"}.

    Mengembalikan {"manifest", "files"}. FileExistsError bila berkas terkunci sudah ada dengan isi lain."""
    folder = Path(folder)
    contents = [(DATA_FILE, csv_bytes(df), df),
                (SPEC_FILE, json.dumps(feature_spec or [], ensure_ascii=False, indent=1).encode("utf-8"), None)]
    if context is not None:
        contents.append((CONTEXT_FILE, json.dumps(context, ensure_ascii=False, indent=1).encode("utf-8"), None))
    files = {name: str(write_once(folder / name, content)) for name, content, _ in contents}
    today = time.strftime("%Y-%m-%d")
    manifest = {
        "name": NAME, "status": "locked (a new file is written when the data changes; this file is never edited)", "locked_date": today,
        "approved_by": {"point": "HC1", **hc}, "run": {"thread": thread, "round": round_},
        "files": [_entry(name, content, frame) for name, content, frame in contents],
        "derived_from": {role: {"file": Path(p).name, "sha256": sha256(p)} for role, p in derived_from.items() if p},
        "checks": checks,
        "history": [{"date": today, "event": "locked by the orchestrator from raw data after HC1", "hc_id": hc["id"], "thread": thread}],
    }
    path = write_once(folder / MANIFEST_FILE, json.dumps(manifest, ensure_ascii=False, indent=1, default=str).encode("utf-8"))
    return {"manifest": str(path), "files": files}


def verify(folder) -> dict:
    """Mencocokkan hash berkas di manifest. {"status", "files": {nama: status}, "manifest"?}."""
    path = Path(folder) / MANIFEST_FILE
    if not path.is_file():
        return {"status": MISSING, "files": {}}
    manifest = json.loads(path.read_text(encoding="utf-8"))
    files = {}
    for e in manifest["files"]:
        p = Path(folder) / e["path"]
        files[e["path"]] = MISSING if not p.is_file() else (MATCH if sha256(p) == e["sha256"] else HASH_MISMATCH)
    status = MATCH if files and all(s == MATCH for s in files.values()) else (HASH_MISMATCH if HASH_MISMATCH in files.values() else MISSING)
    return {"status": status, "files": files, "manifest": manifest}
