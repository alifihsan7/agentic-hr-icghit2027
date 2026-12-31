"""Uji tahap 1 (pemuat raw data) dan tahap 2 (Pre-processing) dataset utama dengan data sintetis kecil.

Uji data nyata aktif bila AGENTIC_DS_RAW_DIR menunjuk folder raw data; tanpa itu dilewati."""
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from agentic_ds.stages.stage1_raw_data import loader
from agentic_ds.stages.stage2_preprocessing import pipeline

MAIN_MANIFEST = Path(__file__).resolve().parents[1] / "data" / "manifests" / "main_dataset_v1.manifest.json"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def make_raw(root: Path):
    """Folder raw data sintetis dengan subfolder seperti sumbernya."""
    d = root / "source"
    d.mkdir(parents=True)
    pd.DataFrame({"EmployeeNumber": [1, 2, 3], "Attrition": ["Yes", "No", "No"], "Over18": ["Y"] * 3, "StandardHours": [80] * 3,
                  "Age": [30, 40, 50]}).to_csv(d / loader.FILE_NAME, index=False)


class TestLoader(unittest.TestCase):
    def test_finds_file_by_name_in_any_subfolder(self):
        with tempfile.TemporaryDirectory() as t:
            make_raw(Path(t) / "deep" / "er")
            self.assertEqual(loader.find_file(t).name, loader.FILE_NAME)
            self.assertEqual(len(loader.load(t)), 3)

    def test_missing_file_has_clear_message(self):
        with tempfile.TemporaryDirectory() as t:
            with self.assertRaises(FileNotFoundError) as e:
                loader.find_file(t)
            self.assertIn("data/README.md", str(e.exception))
        with self.assertRaisesRegex(FileNotFoundError, "does not exist"):
            loader.find_file(Path(t) / "missing")


class TestRules(unittest.TestCase):
    def test_duplicate_ids_rejected(self):
        with self.assertRaisesRegex(pipeline.RawDataError, "^1 EmployeeNumber ganda$"):
            pipeline.preprocess(pd.DataFrame({"EmployeeNumber": [1, 1, 2], "x": [1, 2, 3]}))

    def test_missing_values_rejected_with_columns(self):
        df = pd.DataFrame({"EmployeeNumber": [1, 2, 3], "Age": [30, None, None], "JobRole": ["a", "b", None], "x": [1, 2, 3]})
        with self.assertRaisesRegex(pipeline.RawDataError, r"^nilai kosong di kolom Age \(2\), JobRole \(1\)$"):
            pipeline.preprocess(df)

    def test_drops_constant_keeps_sensitive(self):
        df = pd.DataFrame({"EmployeeNumber": [1, 2], "Age": [30, 40], "Over18": ["Y", "Y"], "Gender": ["F", "M"]})
        out, constant, notes = pipeline.preprocess(df)
        self.assertEqual(constant, ["Over18"])
        self.assertEqual(list(out.columns), ["EmployeeNumber", "Age", "Gender"])
        self.assertIn("HC1-006", notes)
        self.assertIn("Diperiksa: tidak ada EmployeeNumber ganda dan tidak ada nilai kosong.", notes)


class TestRun(unittest.TestCase):
    def test_run_writes_csv_and_notes_and_leaves_input_untouched(self):
        with tempfile.TemporaryDirectory() as t:
            raw, out = Path(t) / "raw", Path(t) / "out"
            make_raw(raw)
            before = {p.name: sha(p) for p in raw.rglob("*.csv")}
            r = pipeline.run(raw, out)
            self.assertEqual(sorted(p.name for p in out.iterdir()), sorted([pipeline.OUTPUT_FILE, pipeline.NOTES_FILE]))
            self.assertEqual(r["file"], str(out / pipeline.OUTPUT_FILE))
            self.assertEqual(r["constant_columns"], ["Over18", "StandardHours"])
            self.assertEqual(r["shape"], (3, 3))
            self.assertEqual(list(pd.read_csv(r["file"]).columns), ["EmployeeNumber", "Attrition", "Age"])
            self.assertEqual({p.name: sha(p) for p in raw.rglob("*.csv")}, before)
            notes = Path(r["notes"]).read_text(encoding="utf-8")
            self.assertTrue(notes.startswith("# Catatan tinjauan"))
            self.assertIn("Dataset utama:", notes)


@unittest.skipUnless(os.environ.get("AGENTIC_DS_RAW_DIR"), "set AGENTIC_DS_RAW_DIR ke folder raw data untuk uji data nyata")
class TestRealData(unittest.TestCase):
    """Hasil Pre-processing harus identik byte dengan hasil Pre-processing yang tercatat di data resmi `main_dataset_v1` (sama dengan putaran pertama)."""

    def test_matches_main_dataset_manifest(self):
        ref = json.loads(MAIN_MANIFEST.read_text(encoding="utf-8"))["derived_from"]["preprocessed"]["sha256"]
        with tempfile.TemporaryDirectory() as t:
            r = pipeline.run(os.environ["AGENTIC_DS_RAW_DIR"], t)
            self.assertEqual(sha(r["file"]), ref)
            self.assertEqual(r["shape"], (1470, 32))

if __name__ == "__main__":
    unittest.main()
