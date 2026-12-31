"""Uji common/findings.py: temuan hanya lewat `ref` dari alat."""
import unittest

from agentic_ds.common.findings import EVIDENCE_LIMIT, FindingRecorder


class TestFindingRecorder(unittest.TestCase):
    def make(self):
        return FindingRecorder(["duplicate_id", "other"])

    def test_store_gives_sorted_unique_ids_and_numbered_refs(self):
        f = self.make()
        self.assertIsNone(f.store([]))
        self.assertEqual(f.refs, {})
        self.assertEqual((f.store([3, 1, 3]), f.store(["7"])), ("h1", "h2"))
        self.assertEqual(f.refs, {"h1": [1, 3], "h2": [7]})

    def test_record_needs_known_ref_category_and_severity(self):
        f = self.make()
        ref = f.store([5, 2])
        self.assertIn("category", f.record_finding("made_up", "x", ref, "high", "bukti")["error"])
        self.assertIn("unknown ref", f.record_finding("other", "x", "h9", "high", "bukti")["error"])
        self.assertIn("severity", f.record_finding("other", "x", ref, "tinggi", "bukti")["error"])
        self.assertEqual(f.findings, [])
        self.assertEqual(f.record_finding("other", "x", ref, "low", "bukti"), {"recorded": True, "findings": 1, "ids": 2})
        self.assertEqual(f.findings, [{"category": "other", "column": "x", "ids": [2, 5], "severity": "low", "evidence": "bukti"}])

    def test_long_evidence_is_truncated_with_marker(self):
        f = self.make()
        f.record_finding("other", "x", f.store([1]), "low", "b" * (EVIDENCE_LIMIT + 50))
        evidence = f.findings[0]["evidence"]
        self.assertTrue(evidence.startswith("b" * EVIDENCE_LIMIT + "…[truncated by tool"))
        self.assertIn(str(EVIDENCE_LIMIT + 50), evidence)

    def test_finish_keeps_full_summary(self):
        f = self.make()
        self.assertIsNone(f.summary)
        self.assertEqual(f.finish("r" * 5000), {"finished": True})
        self.assertEqual(f.summary, "r" * 5000)

    def test_recorder_tools(self):
        f = self.make()
        tools = {t.name: t for t in f.recorder_tools()}
        self.assertEqual(list(tools), ["record_finding", "finish"])
        self.assertIn("duplicate_id | other", tools["record_finding"].parameters["properties"]["category"]["description"])
        tools["finish"].func(summary="selesai")
        self.assertEqual(f.summary, "selesai")


if __name__ == "__main__":
    unittest.main()
