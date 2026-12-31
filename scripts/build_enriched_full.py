"""Rebuild data/enriched/enriched_full.csv: the locked table plus the ten approved domain features.

Group medians use all 1,470 employees here. The experiments in the paper recompute them on each training fold.
Run from the repository root after `pip install -e .`: python scripts/build_enriched_full.py"""
import json
from pathlib import Path

import pandas as pd

from agentic_ds.common.locked_files import write_csv
from agentic_ds.stages.stage3_enrichment.enrichment import build_vocabulary, compute_features

FOLDER = Path(__file__).resolve().parents[1] / "data" / "enriched"


def build() -> pd.DataFrame:
    df = pd.read_csv(FOLDER / "enriched.csv")
    spec = json.loads((FOLDER / "feature_spec.json").read_text(encoding="utf-8"))
    return pd.concat([df, compute_features(spec, df, build_vocabulary(df))], axis=1)


if __name__ == "__main__":
    full = build()
    print(write_csv(full, FOLDER / "enriched_full.csv"), full.shape)
