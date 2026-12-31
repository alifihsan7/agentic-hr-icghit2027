"""Uji common/human_cooperate.py (DecisionLog)."""
import tempfile
import unittest
from pathlib import Path

from agentic_ds.common.human_cooperate import DecisionLog
from agentic_ds.common.memory import append_jsonl

BASE = dict(point="HC1", dataset="development", subject="justification_note", finding="narasi menyebut nama kolom label",
            decision="approve", reason="mengutip kolom data, bukan alasan HR", kind="design_calibration", impact="21% narasi lama")


class TestDecisionLog(unittest.TestCase):
    def make(self):
        return DecisionLog(Path(tempfile.mkdtemp()) / "hc.jsonl")

    def test_record_and_read(self):
        log = self.make()
        self.assertEqual(log.record(**BASE), {"accepted": True, "id": "HC1-001"})
        e = log.get("HC1-001")
        self.assertEqual((e["decision"], e["author"], e["source"]), ("approve", "human", "notebook"))
        self.assertEqual(log.record(**{**BASE, "point": "HC2"})["id"], "HC2-001")
        self.assertEqual(log.record(**BASE)["id"], "HC1-002")
        self.assertIsNone(log.get("HC1-009"))

    def test_agent_may_not_record(self):
        log = self.make()
        self.assertFalse(log.record(**BASE, author="agent")["accepted"])
        self.assertEqual(log.all(), [])

    def test_input_validation(self):
        log = self.make()
        for field, value in (("kind", "other"), ("point", "HC9"), ("decision", "maybe"),
                             ("decision", "reject")):
            self.assertFalse(log.record(**{**BASE, field: value})["accepted"], field)
        with self.assertRaises(TypeError):
            log.record(**{k: v for k, v in BASE.items() if k != "kind"})
        for field in ("dataset", "subject", "finding", "reason"):
            self.assertFalse(log.record(**{**BASE, "decision": "rework", field: "  "})["accepted"], field)
        for decision in ("revise", "rework"):
            self.assertFalse(log.record(**{**BASE, "decision": decision, "reason": ""})["accepted"], decision)
        for field in ("dataset", "subject", "finding"):
            self.assertFalse(log.record(**{**BASE, "decision": "approve", field: " "})["accepted"], field)
        self.assertEqual(log.all(), [])
        r = log.record(**{**BASE, "decision": "approve", "reason": ""})
        self.assertTrue(r["accepted"])
        self.assertEqual(log.get(r["id"])["reason"], "")

    def test_simulated_author_kept(self):
        log = self.make()
        hc = log.record(**BASE, author="simulated_experiment")["id"]
        self.assertEqual(log.get(hc)["author"], "simulated_experiment")

    def test_same_id_rows_merge_latest_wins(self):
        log = self.make()
        hc = log.record(**BASE)["id"]
        append_jsonl(log.path, {"id": hc, "impact": "baru"})
        self.assertEqual([(e["id"], e["impact"], e["decision"]) for e in log.all()], [(hc, "baru", "approve")])


if __name__ == "__main__":
    unittest.main()
