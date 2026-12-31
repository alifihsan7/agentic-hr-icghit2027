"""Uji common/memory.py dengan `check` contoh (aturan per tahap diuji di uji tahapnya)."""
import tempfile
import unittest
from pathlib import Path

from agentic_ds.common.memory import Memory, append_jsonl, normalize, phrase_is_specific, read_jsonl


def check_upper_bound(entry):
    """Contoh `check` tahap: hanya kategori lunak `other_outlier` dengan batas numerik pada kolom tertentu."""
    rule = entry["rule"]
    if entry["category"] != "other_outlier":
        return f"category '{entry['category']}' is not allowed"
    if rule.get("kind") != "reasonable_upper_bound" or not rule.get("column") or not isinstance(rule.get("value"), (int, float)):
        return "rule must name a column and a numeric value"
    return None


BASE = dict(agent="validation", dataset="retention", category="other_outlier",
            rule={"kind": "reasonable_upper_bound", "column": "MonthlyIncome", "value": 19999},
            description="Pendapatan sampai 19.999 wajar.", decision="accepted", reason="maksimum data tepercaya", author="human",
            check=check_upper_bound)


class TestMemory(unittest.TestCase):
    def make(self):
        return Memory(Path(tempfile.mkdtemp()) / "m.jsonl")

    def test_write_and_read(self):
        m = self.make()
        self.assertEqual(m.write(**BASE), {"accepted": True, "id": "M-001"})
        self.assertEqual(len(m.active("validation", "retention")), 1)
        self.assertEqual(m.active("validation", "development"), [])
        self.assertEqual(m.active("analytics"), [])
        self.assertEqual(m.rules("validation", "retention", "reasonable_upper_bound")[0]["rule"]["value"], 19999)
        self.assertEqual(m.rules("validation", "retention", "forbidden_phrase"), [])
        text = m.context_text("validation", "retention")
        self.assertIn("[M-001]", text); self.assertIn("Decision: accepted", text)

    def test_only_binding_authors_write(self):
        m = self.make()
        self.assertFalse(m.write(**{**BASE, "author": "agent"})["accepted"])
        self.assertTrue(m.write(**{**BASE, "author": "simulated_experiment"})["accepted"])
        self.assertEqual(m.active()[0]["author"], "simulated_experiment")

    def test_check_rejection_is_returned_and_nothing_written(self):
        m = self.make()
        r = m.write(**{**BASE, "category": "duplicate_id"})
        self.assertEqual(r, {"accepted": False, "reason": "category 'duplicate_id' is not allowed"})
        self.assertFalse(m.write(**{**BASE, "rule": {"kind": "reasonable_upper_bound", "column": "MonthlyIncome", "value": "big"}})["accepted"])
        self.assertFalse(m.write(**{**BASE, "rule": {"column": "MonthlyIncome"}})["accepted"])
        self.assertEqual(m.entries(), [])

    def test_check_sees_full_entry_including_hc_source(self):
        seen = []
        Memory(Path(tempfile.mkdtemp()) / "m.jsonl").write(**{**BASE, "check": lambda e: seen.append(e)}, hc_source="HC1-001")
        self.assertEqual((seen[0]["hc_source"], seen[0]["agent"], seen[0]["status"]), ("HC1-001", "validation", "active"))

    def test_revoke_keeps_history(self):
        m = self.make(); m.write(**BASE)
        self.assertFalse(m.revoke("M-001", "salah", "agent")["revoked"])
        self.assertFalse(m.revoke("M-009", "salah", "human")["revoked"])
        self.assertTrue(m.revoke("M-001", "salah", "human")["revoked"])
        self.assertEqual(m.active(), [])
        self.assertEqual(len(m.entries()), 2)
        self.assertEqual(m.write(**BASE)["id"], "M-002")

    def test_observation_never_applied(self):
        m = self.make()
        self.assertEqual(m.record_observation(agent="validation", dataset="retention", text="mungkin pencilan alami"), {"recorded": True, "id": "M-001"})
        self.assertEqual(m.active(), [])
        self.assertEqual(m.context_text("validation", "retention"), "")
        m.write(**BASE)
        self.assertEqual([(e["id"], e["status"]) for e in m.observations()], [("M-001", "unverified")])

    def test_latest_rule_last(self):
        m = self.make(); m.write(**BASE)
        m.write(**{**BASE, "rule": {**BASE["rule"], "value": 15000}})
        self.assertEqual([e["rule"]["value"] for e in m.rules("validation", "retention", "reasonable_upper_bound")], [19999, 15000])


class TestJsonl(unittest.TestCase):
    def test_append_and_read(self):
        f = Path(tempfile.mkdtemp()) / "x.jsonl"
        self.assertEqual(read_jsonl(f), [])
        append_jsonl(f, {"a": 1})
        with open(f, "a", encoding="utf-8") as h:
            h.write("\n  \n")
        append_jsonl(f, {"b": Path("p")})
        self.assertEqual(read_jsonl(f), [{"a": 1}, {"b": "p"}])


class TestPhrase(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(normalize("Kinerja STABIL, dan  konsisten!"), "kinerja stabil dan konsisten")

    def test_phrase_must_be_specific(self):
        self.assertTrue(phrase_is_specific("Kinerja stabil dan konsisten"))
        for phrase in ("stabil", "kinerja stabil", "a b c", "", None, 5):
            self.assertFalse(phrase_is_specific(phrase), phrase)


if __name__ == "__main__":
    unittest.main()
