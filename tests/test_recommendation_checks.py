"""Uji pemeriksa rekomendasi bersama Analytics (d Cohen, nilai teks, klaim, angka)."""
import math
import unittest

import numpy as np

from agentic_ds.common import recommendation_checks as rc


class TestCohenD(unittest.TestCase):
    def test_value_and_empty_cells(self):
        self.assertAlmostEqual(rc.cohen_d([1, 2, 3], [2, 3, 4]), -1.0)
        self.assertAlmostEqual(rc.cohen_d([1, 2, 3, np.nan], [2, 3, 4]), -1.0)                    # sel kosong dibuang
        self.assertTrue(math.isnan(rc.cohen_d([1], [2, 3])))
        self.assertTrue(math.isnan(rc.cohen_d([1, np.nan], [2, 3])))
        self.assertEqual(rc.cohen_d([2, 2], [2, 2]), 0.0)


class TestText(unittest.TestCase):
    def test_unescape_text_recursive(self):
        x = {"summary": "Research &amp; Development", "items": [{"action": "R&amp;D &lt;tim&gt;", "n": 2}], "limits": None}
        self.assertEqual(rc.unescape_text(x), {"summary": "Research & Development", "items": [{"action": "R&D <tim>", "n": 2}], "limits": None})
        self.assertEqual(rc.unescape_text(["a &amp; b", "c"]), ["a & b", "c"])

    def test_text_values_skip_keys(self):
        self.assertEqual(rc.text_values({"evidence_columns": ["a", {"x": "b"}], "n": 3, "none": None}), "a b 3 ")
        self.assertNotIn("evidence_columns", rc.text_values({"evidence_columns": []}))

    def test_claims(self):
        self.assertEqual(len(rc.claim_problems("Lembur menyebabkan keluar.")), 1)
        self.assertIn("causal", rc.claim_problems("Hasil ini pasti terjadi.")[0])
        self.assertIn("'menurunkan risiko'", rc.claim_problems("Program ini menurunkan risiko keluar.")[0])
        self.assertIn("claimed effect", rc.claim_problems("Mentor dapat mengurangi jumlah karyawan keluar.")[0])
        self.assertEqual(rc.claim_problems("Lembur berasosiasi dengan keluar; kepuasan rendah."), [])
        self.assertEqual(rc.claim_problems("Menurunkan beban kerja tim."), [])

    def test_length_limits(self):
        at = {k: "x" * n for k, n in rc.TEXT_LIMITS.items()}
        over = {k: v + "x" for k, v in at.items()}
        item = lambda t: {"action": t["action"], "evidence_columns": ["c"], "reason": t["reason"]}
        self.assertEqual(rc.length_problems(at["summary"], [item(at), item(at)], at["limits"]), [])
        problems = rc.length_problems(over["summary"], [item(at), item(over), "bukan butir"], over["limits"])
        self.assertEqual([p.split(" has ")[0] for p in problems], ["summary", "limits", "action 2", "reason 2"])
        self.assertIn(f"{rc.TEXT_LIMITS['summary'] + 1} characters, above {rc.TEXT_LIMITS['summary']}", problems[0])
        self.assertEqual(rc.length_problems(None, "bukan daftar", None), [])


class TestNumbers(unittest.TestCase):
    def test_unknown_numbers(self):
        self.assertEqual(rc.unknown_numbers("Nilai 3,5 dan 3.505 dari 12 orang.", {3.5, 12.0}), [])
        self.assertEqual(rc.unknown_numbers("Nilai 3.55 dan 7", {3.5}), ["3.55", "7"])
        self.assertEqual(rc.unknown_numbers("1.234", {1.234}), [])
        self.assertEqual(rc.unknown_numbers("tanpa angka", set()), [])

    def test_numeric_values(self):
        self.assertEqual(rc.numeric_values([-0.5, 2, np.int64(3), np.float64(1.5), "4", None, True, np.bool_(False), float("nan")]), {0.5, 2.0, 3.0, 1.5})


if __name__ == "__main__":
    unittest.main()
