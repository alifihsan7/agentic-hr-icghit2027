"""Tahap 1: membaca raw data IBM HR Analytics Employee Attrition tanpa mengubahnya; berkas dicari lewat nama di bawah `raw_dir`.

`FILE_NAME` sama dengan nama berkas unduhan Kaggle, jadi berkas yang diunduh sendiri langsung ditemukan."""
from pathlib import Path

import pandas as pd

FILE_NAME = "WA_Fn-UseC_-HR-Employee-Attrition.csv"


def find_file(raw_dir) -> Path:
    if not Path(raw_dir).exists():
        raise FileNotFoundError(f"raw data folder does not exist: {raw_dir}")
    for p in Path(raw_dir).rglob(FILE_NAME):
        if p.is_file():
            return p
    raise FileNotFoundError(f"'{FILE_NAME}' not found under {raw_dir} (see data/README.md for sources)")


def load(raw_dir) -> pd.DataFrame:
    return pd.read_csv(find_file(raw_dir))
