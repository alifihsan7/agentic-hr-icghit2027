"""Lokasi data dan keluaran.

Jalur dapat diganti lewat variabel lingkungan:
- AGENTIC_DS_DATA     folder data (bawaan: <akar repositori>/data); raw data di <data>/raw
- AGENTIC_DS_OUTPUTS  folder keluaran (bawaan: <akar repositori>/outputs)

Data tidak disertakan di repositori (lihat data/README.md); manifest data resmi ada di data/manifests/."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("AGENTIC_DS_DATA", ROOT / "data"))
OUTPUTS = Path(os.environ.get("AGENTIC_DS_OUTPUTS", ROOT / "outputs"))
RAW = DATA / "raw"
MATCHES = DATA / "onet_matches_v1.json"                                # tabel padanan O*NET yang dikunci peneliti

