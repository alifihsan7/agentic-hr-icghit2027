"""Uji penulisan data terkunci (common/locked_files.py)."""
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from agentic_ds.common.locked_files import csv_bytes, write_csv, write_once


class TestLockedFiles(unittest.TestCase):
    def test_csv_uses_lf(self):
        self.assertEqual(csv_bytes(pd.DataFrame({"a": [1, 2]})), b"a\n1\n2\n")
        with tempfile.TemporaryDirectory() as t:
            self.assertEqual(write_csv(pd.DataFrame({"a": [1]}), Path(t) / "x" / "f.csv").read_bytes(), b"a\n1\n")

    def test_write_once_never_overwrites(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "d" / "f.csv"
            write_once(p, b"a")
            write_once(p, b"a")
            with self.assertRaises(FileExistsError):
                write_once(p, b"b")
            self.assertEqual(p.read_bytes(), b"a")


if __name__ == "__main__":
    unittest.main()
