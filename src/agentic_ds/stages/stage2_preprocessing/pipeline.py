"""Tahap 2 Pre-processing berbasis aturan. Tanpa encoding dan standarisasi karena agen Enrichment memerlukan nilai asli.

Kolom konstan dibuang; Gender, MaritalStatus, Age dipertahankan tetapi tidak dipakai model utama (HC1-006)."""
from pathlib import Path

import pandas as pd

from agentic_ds.stages.stage1_raw_data import loader

OUTPUT_FILE = "preprocessed.csv"
NOTES_FILE = "preprocessing_notes.md"


class RawDataError(ValueError):
    """Raw data tidak memenuhi syarat Pre-processing; alur berhenti."""


def preprocess(df: pd.DataFrame):
    """Mengembalikan (data, kolom_konstan, catatan). `RawDataError` bila ada ID ganda atau nilai kosong."""
    duplicated = int(df["EmployeeNumber"].duplicated().sum())
    if duplicated:
        raise RawDataError(f"{duplicated} EmployeeNumber ganda")
    missing = {c: int(n) for c, n in df.isna().sum().items() if n}
    if missing:
        raise RawDataError("nilai kosong di kolom " + ", ".join(f"{c} ({n})" for c, n in missing.items()))
    constant = [c for c in df.columns if df[c].nunique() == 1]
    df = df.drop(columns=constant)
    notes = (f"Dataset utama: kolom konstan dibuang {constant}. Diperiksa: tidak ada EmployeeNumber ganda dan tidak ada nilai kosong. "
             "Gender, MaritalStatus, dan Age dipertahankan apa adanya pada tahap ini. "
             "Keputusan HC1-006: ketiganya tidak dipakai pada model utama, hanya untuk audit fairness "
             "dan satu run sensitivitas sebagai lampiran.")
    return df, constant, notes


def run(raw_dir, output_dir) -> dict:
    """Menulis CSV hasil Pre-processing dan catatan tinjauan ke `output_dir`. Mengembalikan {"file", "notes", "shape", "constant_columns"}."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    df, constant, notes = preprocess(loader.load(raw_dir))
    df.to_csv(out / OUTPUT_FILE, index=False)
    (out / NOTES_FILE).write_text("# Catatan tinjauan (hasil Pre-processing)\n\n" + notes, encoding="utf-8")
    return {"file": str(out / OUTPUT_FILE), "notes": str(out / NOTES_FILE), "shape": df.shape, "constant_columns": constant}
