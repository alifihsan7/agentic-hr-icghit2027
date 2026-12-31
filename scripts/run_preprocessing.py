r"""Menjalankan tahap 2 (Pre-processing dataset utama). Raw data dicari lewat nama berkas di bawah --raw-dir.

Contoh:
    python scripts/run_preprocessing.py                 # raw data di data/raw"""
import argparse

from agentic_ds import config
from agentic_ds.stages.stage2_preprocessing.pipeline import run


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--raw-dir", default=str(config.RAW), help="folder raw data (bawaan data/raw; subfolder bebas, berkas dicari lewat nama)")
    p.add_argument("--output", default=str(config.OUTPUTS / "stage2_preprocessing"), help="folder keluaran")
    a = p.parse_args()
    result = run(a.raw_dir, a.output)
    print(f"{result['file']}: {result['shape'][0]} baris x {result['shape'][1]} kolom")
    print("kolom konstan dibuang:", result["constant_columns"])


if __name__ == "__main__":
    main()
