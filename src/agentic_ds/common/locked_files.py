"""Penulisan data terkunci: CSV UTF-8 berakhir baris LF agar hash sama di semua sistem operasi, dan berkas terkunci tidak pernah ditimpa."""
from pathlib import Path

import pandas as pd


def csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False, lineterminator="\n").encode("utf-8")


def write_csv(df: pd.DataFrame, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(csv_bytes(df))
    return path


def write_once(path, content: bytes) -> Path:
    """Menulis berkas terkunci sekali; bila sudah ada dengan isi berbeda, berhenti (buat berkas baru, jangan menimpa)."""
    path = Path(path)
    if path.exists():
        if path.read_bytes() != content:
            raise FileExistsError(f"locked file already exists with different content: {path}")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path
