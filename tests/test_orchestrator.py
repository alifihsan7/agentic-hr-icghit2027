"""Uji orkestrator: masukan, gerbang HC1/HC2/biaya, cabang, penguncian, memori dari gerbang, dan penyambungan agen.

Raw data sintetis kecil; agen diganti fungsi palsu (`mock.patch` pada `orchestrator.agents`) kecuali di uji penyambungan,
yang menjalankan agen sungguhan dengan klien palsu."""
import json
import os
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from langgraph.types import Command

from agentic_ds.common.human_cooperate import DecisionLog
from agentic_ds.common.llm import Response
from tests.fake_llm import FakeProvider
from agentic_ds.common import neo4j_store
from tests import fake_neo4j
from agentic_ds.common.memory import Memory
from agentic_ds.orchestrator import agents as ag
from agentic_ds.stages.stage3_enrichment import enrichment as e
from agentic_ds.orchestrator import lock as lk
from agentic_ds.orchestrator import gates
from agentic_ds.orchestrator.graph import build_graph, gate_text, hc1_review, input_problems, make_checkpointer, thousands
from agentic_ds.stages.stage1_raw_data import loader
from agentic_ds.stages.stage5_knowledge_transformation import graph as graph_stage
from agentic_ds.stages.stage6_analytics import analytics as analytics_stage
from agentic_ds.stages.stage6_analytics import development as an_dev
from tests.test_stage4_validation import SPEC, preprocessed as d2_preprocessed


def setUpModule():
    warnings.simplefilter("ignore", RuntimeWarning)


def make_raw(root: Path):
    """Raw data sintetis dataset utama: kolom yang dibutuhkan aturan ditambah dua kolom konstan."""
    d = root / "source"
    d.mkdir(parents=True)
    df = d2_preprocessed()
    i = pd.Series(range(len(df)))
    df = df.assign(Age=25 + i % 30, Gender=["Male", "Female"] * (len(df) // 2) + ["Male"] * (len(df) % 2), MaritalStatus=i.map(lambda k: ["Single", "Married"][k % 2]),
                   JobInvolvement=1 + i % 4, TrainingTimesLastYear=i % 6, RelationshipSatisfaction=1 + i % 4, Education=1 + i % 5,
                   EducationField=i.map(lambda k: ["Medical", "Life Sciences"][k % 2]), Over18="Y", StandardHours=80,
                   JobRole=df["Department"].map({"Sales": "Sales Executive", "Research & Development": "Research Scientist", "Human Resources": "Human Resources"}))
    df.to_csv(d / loader.FILE_NAME, index=False)


def fake_retention(settings, df, limits, out_dir, name, correction=None):
    """Fase fitur domain Enrichment: usulan fitur SPEC."""
    return {"status": "finished", "steps": 2, "tokens": 5, "proposals": len(SPEC)}, [dict(s) for s in SPEC]


def fake_development(settings, data, limits, out_dir, name, memory=None):
    """Fase Development tanpa model: prioritas dari kode, tanpa rekomendasi."""
    counts = data.table["priority"].value_counts()
    return {"status": "finished", "steps": 1, "tokens": 2, "recommendations": [], "priority_counts": {k: int(counts.get(k, 0)) for k in ("high", "medium", "low")}}


def approve(**extra):
    return {"decision": "approve", "reason": "", **extra}


def revise(**extra):
    return {"decision": "revise", "reason": "pilihan manusia", **extra}


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        make_raw(self.root / "raw")
        self.settings = ag.AgentSettings(client_factory=lambda name, d, limits: FakeProvider([]), pause=0)
        fake_neo4j.SERVER.clear()

    def tearDown(self):
        self.tmp.cleanup()

    def state(self, **kw):
        return {"mode": "from_raw", "raw_dir": str(self.root / "raw"), "output_dir": str(self.root / "out"), "hc_log": str(self.root / "hc.jsonl"),
                "hc_kind": "manual_test", "agents": [], "max_rounds": 2, **kw}

    def start(self, graph=None, thread="t1", **kw):
        self.graph = graph or build_graph(self.settings)
        self.cfg = {"configurable": {"thread_id": thread}}
        return self.graph.invoke(self.state(**kw), config=self.cfg)

    def answer(self, value):
        return self.graph.invoke(Command(resume=value), config=self.cfg)

    @staticmethod
    def gate(result):
        return result["__interrupt__"][0].value if "__interrupt__" in result else None


class TestInputs(unittest.TestCase):
    def test_problems(self):
        with tempfile.TemporaryDirectory() as t:
            ok = {"mode": "from_raw", "raw_dir": t}
            self.assertEqual(input_problems(ok), [])
            cases = [({"mode": "x"}, "mode must be"), ({"raw_dir": str(Path(t) / "no")}, "raw_dir"), ({"mode": "from_locked"}, "locked_dir"),
                     ({"agents": ["magic"]}, "unknown agents"), ({"mode": "from_locked", "locked_dir": t, "agents": ["enrichment"]}, "skips stage 3"),
                     ({"agents": ["enrichment_development"]}, "unknown agents"), ({"hr_request": {"cluster": "B"}}, "together with analytics"),
                     ({"agents": ["analytics"], "hr_request": {"cluster": "Z"}}, "cluster must be"),
                     ({"agents": ["analytics"], "hr_request": {"cluster": "B", "phase": "fase_1"}}, "phase must be")]
            for change, text in cases:
                with self.subTest(text=text):
                    self.assertTrue(any(text in p for p in input_problems({**ok, **change})), input_problems({**ok, **change}))
            self.assertEqual(input_problems({**ok, "agents": ["analytics"], "hr_request": {"cluster": "B", "phase": "phase_1_0-5"}}), [])

    def test_invalid_input_stops_at_stage1(self):
        r = build_graph().invoke({"mode": "from_raw", "raw_dir": "/no/such/folder"}, config={"configurable": {"thread_id": "x"}})
        self.assertEqual(r["status"], "stopped_invalid_input")
        self.assertNotIn("files", r)


class TestGateChecks(unittest.TestCase):
    def test_hc_answers(self):
        c = gates.hc_check("HC1", feature_names=["a", "b"], context_pairs=["S|X"], rework_allowed=True)
        good = revise(features=["a"])
        self.assertIsNone(c(good))
        self.assertIsNone(c(revise(features=[])))                                 # boleh tidak memilih fitur
        self.assertIsNone(c(approve()))                                            # setuju = semua fitur dan konteks
        self.assertIsNone(c(approve(features=["b", "a"])))
        self.assertIsNone(c(revise(features=["a"], context_rejected=["S|X"])))
        bad = [("text", "object"), ({"decision": "ok"}, "decision must be"), ({"decision": "reject", "reason": "x"}, "decision must be"),
               ({"decision": "defer", "reason": "x"}, "decision must be"), ({"decision": "rework"}, "reason is required"),
               ({"decision": "revise", "reason": " ", "features": []}, "reason is required"),
               (revise(), "features must"), ({**good, "features": ["c"]}, "features must"), ({**good, "features": "a"}, "features must"),
               (approve(features=["a"]), "choose revise to select features"), (approve(features="a"), "choose revise to select features"),
               (approve(context_rejected=["S|X"]), "choose revise to reject context"),
               ({"decision": "rework", "reason": "x", "context_rejected": ["S|X"]}, "context_rejected can only be given at HC1 with decision revise"),
               (revise(features=[], context_rejected=["S|Y"]), "context_rejected must list pairs"),
               ({"decision": "rework", "reason": "x", "phases": ["retention"]}, "phases can only be given at HC2"),
               ({**good, "memory": [{"agent": "analytics"}]}, "memory entry 1"), ({**good, "memory": "x"}, "memory must be"),
               ({**good, "memory_revoke": [{"id": "M-001"}]}, "memory_revoke entry 1")]
        for answer, text in bad:
            with self.subTest(text=text):
                self.assertIn(text, c(answer) or "")
        self.assertIsNone(c({"decision": "rework", "reason": "fitur salah"}))             # koreksi tidak memilih fitur
        self.assertIn("rework is not available", gates.hc_check("HC1", ["a"])({"decision": "rework", "reason": "x"}))
        self.assertIn("at most", c({"decision": "rework", "reason": "x" * (gates.REWORK_NOTE_LIMIT + 1)}))
        self.assertIsNone(c(revise(features=[], reason="x" * (gates.REWORK_NOTE_LIMIT + 1))))               # batas hanya untuk catatan koreksi
        self.assertIsNone(gates.hc_check("HC1")(approve()))
        self.assertIsNone(gates.hc_check("HC1")(revise()))                         # tanpa usulan fitur, revise tidak wajib memilih fitur
        entry = {"agent": "validation", "dataset": "retention", "category": "other_outlier", "rule": {"kind": "x"}, "description": "d", "decision": "accepted"}
        self.assertIsNone(gates.hc_check("HC1")(approve(memory=[entry])))
        self.assertIn("memory entry 1", gates.hc_check("HC2")(approve(memory=[entry])))
        self.assertIn("memory entry 1", gates.hc_check("HC1")(approve(memory=[{**entry, "decision": "maybe"}])))
        self.assertIn("memory entry 1", gates.hc_check("HC1")(approve(memory=[{**entry, "dataset": "development"}])))   # Validation hanya retention
        analytics = {**entry, "agent": "analytics", "dataset": "development"}
        self.assertIsNone(gates.hc_check("HC2")(approve(memory=[analytics])))
        self.assertIn("analytics: retention/development", gates.hc_check("HC2")(approve(memory=[{**analytics, "agent": "kt"}])))   # KT hanya retention
        self.assertIn("at most", gates.hc_check("HC2")(approve(memory_revoke=[{"id": "M", "reason": "r"}] * 11)))

    def test_hc2_rework_answers(self):
        c = gates.hc_check("HC2", rework_allowed=True, phases=["retention", "development"])
        self.assertIsNone(c({"decision": "rework", "reason": "perjelas"}))                     # tanpa phases = semua fase
        self.assertIsNone(c({"decision": "rework", "reason": "perjelas", "phases": ["development"]}))
        self.assertIsNone(c({"decision": "rework", "reason": "x" * gates.REWORK_NOTE_LIMIT}))
        bad = [({"decision": "rework", "reason": "x" * (gates.REWORK_NOTE_LIMIT + 1)}, "at most"),
               ({"decision": "rework", "reason": "x", "phases": []}, "phases must list"),
               ({"decision": "rework", "reason": "x", "phases": "retention"}, "phases must list"),
               ({"decision": "rework", "reason": "x", "phases": ["retention", "other"]}, "phases must list"),
               ({"decision": "approve", "phases": ["retention"]}, "phases can only be given at HC2 with decision rework"),
               ({"decision": "rework", "reason": "x", "features": []}, None)]
        for answer, text in bad:
            with self.subTest(answer=answer):
                if text is None:
                    self.assertIsNone(c(answer))
                else:
                    self.assertIn(text, c(answer) or "")
        self.assertIn("rework is not available", gates.hc_check("HC2", phases=["retention"])({"decision": "rework", "reason": "x"}))

    def test_gate_options(self):
        o = gates.gate_options("HC1")
        self.assertEqual([(x["decision"], x["label"], x["available"]) for x in o],
                         [("approve", "setuju", True), ("revise", "setuju dengan koreksi", True), ("rework", "koreksi", True)])
        self.assertEqual([x["help"] for x in o], [gates.DECISION_HELP["HC1"][d] for d in ("approve", "revise", "rework")])
        self.assertFalse(any("note" in x for x in o))
        closed = gates.gate_options("HC2", "budget")
        self.assertEqual([x["available"] for x in closed], [True, True, False])
        self.assertEqual((closed[2]["note"], closed[0]["help"]), ("Sisa batas agen habis.", gates.DECISION_HELP["HC2"]["approve"]))
        self.assertFalse(any("note" in x for x in closed[:2]))

    def test_loops_per_agent(self):
        """Plafon total yang disetujui = batas x loop; tiap loop mendapat batas penuh."""
        self.assertEqual((ag.loops("enrichment"), ag.loops("enrichment", context=True)), (1, 2))   # fitur, dan konteks bila ada padanan
        self.assertEqual(ag.loops("analytics"), 2 + 2)                             # fase Retention dan Development + 2 blok individu Development
        self.assertEqual(ag.loops("analytics", 31), 2 + 2 + 2)                     # + blok program 30 karyawan; blok tidak penuh tetap satu loop
        self.assertEqual((ag.loops("validation"), ag.loops("knowledge_transformation")), (1, 1))

    def test_cost_answers(self):
        c = gates.cost_check(["knowledge_transformation"], ["retention"])
        self.assertIsNone(c({"approve": True, "limits": {"knowledge_transformation": {"max_calls": 5}}, "sizes": {"retention": 3}}))
        bad = [(None, "approve"), ({"approve": "yes"}, "approve"), ({"approve": False}, "reason is required"),
               ({"approve": True, "limits": {"kt_development": {"max_calls": 5}}}, "unknown agent"),
               ({"approve": True, "limits": {"knowledge_transformation": {"max_calls": 0}}}, "positive integers"),
               ({"approve": True, "limits": {"knowledge_transformation": {"steps": 4}}}, "positive integers"),
               ({"approve": True, "limits": {"knowledge_transformation": {"max_calls": True}}}, "positive integers"),
               ({"approve": True, "sizes": {"development": 3}}, "does not apply"), ({"approve": True, "sizes": {"retention": 0}}, "positive integer")]
        for answer, text in bad:
            with self.subTest(text=text):
                self.assertIn(text, c(answer) or "")


class TestFlowWithoutAgents(Base):
    def test_full_run_locks_and_records_human_decisions(self):
        r = self.start()
        v = self.gate(r)
        self.assertEqual((v["point"], v["feature_proposals"]), ("HC1", []))
        self.assertNotIn("departments", v)
        self.assertIn("Validation (pemeriksa kode)", v["summary"])
        self.assertEqual(([o["available"] for o in v["options"]], v["waiting_note"]), ([True, True, True], gates.WAITING_NOTE))
        r = self.answer(approve())
        self.assertEqual(self.gate(r)["point"], "HC2")
        self.assertIn("acuan (konfigurasi tetap di kode)", self.gate(r)["summary"])
        r = self.answer({"decision": "revise", "reason": "arah perlu dipertajam"})
        self.assertEqual((r["status"], r["hc_ids"]), ("finished", ["HC1-001", "HC2-001"]))
        locked = Path(r["files"]["locked_dir"])
        self.assertEqual(locked, self.root / "out" / "locked" / "t1")
        check = lk.verify(locked)
        self.assertEqual(check["status"], lk.MATCH)
        self.assertEqual(sorted(check["files"]), sorted([lk.DATA_FILE, lk.SPEC_FILE]))
        self.assertEqual((check["manifest"]["name"], check["manifest"]["approved_by"]["id"]), (lk.NAME, "HC1-001"))
        self.assertEqual(check["manifest"]["history"][0]["thread"], "t1")
        self.assertTrue(check["manifest"]["locked_date"] and check["manifest"]["status"].startswith("locked"))
        self.assertEqual(r["graph"]["source"], "reference")
        self.assertTrue({"training_gap", "career_velocity"} <= set(pd.read_csv(locked / lk.DATA_FILE).columns))   # indikator Development ikut dikunci
        self.assertTrue(r["graph"]["reference_passed"])
        self.assertEqual({e["dataset"] for e in DecisionLog(self.root / "hc.jsonl").all()}, {"dataset utama"})
        log = DecisionLog(self.root / "hc.jsonl").all()
        self.assertEqual([(e["point"], e["decision"], e["author"], e["kind"]) for e in log],
                         [("HC1", "approve", "human", "manual_test"), ("HC2", "revise", "human", "manual_test")])
        self.assertTrue(any("stage6: dilewati" in line for line in r["log"]))

    def test_rework_loops_until_max_rounds(self):
        self.start(max_rounds=2)
        r = self.answer({"decision": "rework", "reason": "ulang"})
        v = self.gate(r)
        self.assertEqual((v["point"], v["round"]), ("HC1", 2))
        self.assertEqual([(o["decision"], o["available"]) for o in v["options"]], [("approve", True), ("revise", True), ("rework", False)])
        self.assertEqual(v["options"][2]["note"], gates.REWORK_CLOSED["rounds"])
        self.assertTrue((self.root / "out" / "round2" / "stage3_enrichment" / lk.DATA_FILE).is_file())
        self.assertFalse((self.root / "out" / "locked").exists())
        r = self.answer({"decision": "rework", "reason": "masih salah"})
        self.assertIn("rework is not available", self.gate(r)["error"])                 # putaran habis: gerbang tetap terbuka
        r = self.answer(approve())
        self.assertEqual(self.gate(r)["point"], "HC2")
        log = DecisionLog(self.root / "hc.jsonl").all()
        self.assertEqual([(e["id"], e["decision"]) for e in log], [("HC1-001", "rework"), ("HC1-002", "approve")])
        self.assertIn("agen Enrichment diminta memperbaiki", log[0]["impact"])

    def test_hc2_without_analytics_cannot_rework(self):
        self.start()
        v = self.gate(self.answer(approve()))
        self.assertEqual((v["phases"], v["options"][2]["available"], v["options"][2]["note"]), ([], False, gates.REWORK_CLOSED["not_run"]))
        r = self.answer({"decision": "rework", "reason": "revisi"})
        self.assertIn("rework is not available", self.gate(r)["error"])

    def test_invalid_answer_asks_again(self):
        self.start()
        r = self.answer({"decision": "rework"})
        self.assertIn("reason is required", self.gate(r)["error"])
        self.assertEqual(DecisionLog(self.root / "hc.jsonl").all(), [])
        r = self.answer(approve())
        self.assertEqual(self.gate(r)["point"], "HC2")

    def test_stage1_and_stage2_log_row_count(self):
        f = next((self.root / "raw").rglob(loader.FILE_NAME))
        small = pd.read_csv(f)
        big = pd.concat([small] * 25, ignore_index=True)
        big["EmployeeNumber"] = range(1, len(big) + 1)
        big.to_csv(f, index=False)
        r = self.start()
        self.assertIn("stage1_raw_data: data IBM HR Attrition ditemukan, 1.500 baris", r["log"])
        self.assertIn("stage2_preprocessing: 1.500 baris, 29 kolom; 2 kolom bernilai tetap dibuang (Over18, StandardHours)", r["log"])
        self.assertEqual(self.gate(r)["point"], "HC1")

    def test_thousands_separator(self):
        self.assertEqual([thousands(n) for n in (60, 1470, 1234567)], ["60", "1.470", "1.234.567"])

    def test_stage2_stops_on_invalid_raw_data(self):
        f = next((self.root / "raw").rglob(loader.FILE_NAME))
        df = pd.read_csv(f)
        df.loc[0, "EmployeeNumber"] = df.loc[1, "EmployeeNumber"]
        df.to_csv(f, index=False)
        r = self.start()
        self.assertEqual(r["status"], "stopped_raw_data_invalid")
        self.assertEqual(r["log"][-1], "stage2_preprocessing: raw data tidak bisa dipakai, 1 EmployeeNumber ganda; alur dihentikan")
        self.assertNotIn("preprocessed", r.get("files") or {})

    def test_from_locked_checks_hashes(self):
        self.start()
        self.answer(approve())
        locked = self.answer(approve())["files"]["locked_dir"]
        r = self.start(thread="f1", mode="from_locked", locked_dir=locked, output_dir=str(self.root / "out2"))
        self.assertEqual(self.gate(r)["point"], "HC1")
        r = self.answer(approve())
        self.assertEqual(self.gate(r)["point"], "HC2")
        self.assertFalse((self.root / "out2" / "locked").exists())
        r = self.start(thread="f1b", mode="from_locked", locked_dir=locked, output_dir=str(self.root / "out2"))
        self.assertEqual(self.gate(r)["options"][2]["note"], gates.REWORK_CLOSED["locked"])  # data terkunci: agen Enrichment tidak berjalan lagi
        r = self.answer({"decision": "rework", "reason": "data terkunci salah"})
        self.assertIn("rework is not available", self.gate(r)["error"])
        csv = Path(locked) / lk.DATA_FILE
        csv.write_bytes(csv.read_bytes() + b"\n")
        r = self.start(thread="f2", mode="from_locked", locked_dir=locked, output_dir=str(self.root / "out3"))
        self.assertEqual(r["status"], "stopped_locked_mismatch")
        empty = self.root / "empty"
        empty.mkdir()
        self.assertEqual(self.start(thread="f3", mode="from_locked", locked_dir=str(empty))["status"], "stopped_locked_missing")

    def test_sqlite_checkpoint_resumes_in_new_graph(self):
        db = self.root / "cp.sqlite"
        saver = make_checkpointer(db)
        self.start(graph=build_graph(self.settings, checkpointer=saver))
        saver.conn.close()
        saver = make_checkpointer(db)
        try:
            self.graph = build_graph(self.settings, checkpointer=saver)
            self.assertEqual(self.gate(self.answer(approve()))["point"], "HC2")
        finally:
            saver.conn.close()


class TestAgentsInFlow(Base):
    def test_features_decided_at_hc1_and_locked(self):
        with mock.patch.object(ag, "retention_enrichment", fake_retention):
            r = self.start(agents=["enrichment"])
            v = self.gate(r)
            self.assertEqual([f["name"] for f in v["feature_proposals"]], [s["name"] for s in SPEC])
            self.assertEqual(set(v["feature_checks"]), {s["name"] for s in SPEC})
            r = self.answer({"decision": "revise", "reason": "satu fitur saja", "features": ["relative_pay"]})
        self.assertEqual(self.gate(r)["point"], "HC2")
        locked = Path(self.graph.get_state(self.cfg).values["files"]["locked_dir"])
        spec = json.loads((locked / lk.SPEC_FILE).read_text(encoding="utf-8"))
        self.assertEqual([(s["name"], s["hc1_decision"]) for s in spec], [("relative_pay", "HC1-001 revise")])
        self.assertEqual(lk.verify(locked)["status"], lk.MATCH)

    def test_approve_locks_every_proposed_feature(self):
        with mock.patch.object(ag, "retention_enrichment", fake_retention):
            self.start(agents=["enrichment"])
            r = self.answer(approve())
        self.assertEqual(self.gate(r)["point"], "HC2")
        locked = Path(self.graph.get_state(self.cfg).values["files"]["locked_dir"])
        spec = json.loads((locked / lk.SPEC_FILE).read_text(encoding="utf-8"))
        self.assertEqual([(s["name"], s["hc1_decision"]) for s in spec], [(s["name"], "HC1-001 approve") for s in SPEC])

    def test_rework_sends_note_and_drops_previous_round_proposals(self):
        calls = []

        def retention(*args, correction=None):
            calls.append(correction)
            s, spec = fake_retention(*args)
            return s, (spec if len(calls) == 1 else [])
        with mock.patch.object(ag, "retention_enrichment", retention):
            self.start(agents=["enrichment"])
            r = self.answer({"decision": "rework", "reason": "fitur lemah"})
        v = self.gate(r)
        self.assertEqual((v["round"], v["feature_proposals"]), (2, []))
        files = self.graph.get_state(self.cfg).values["files"]
        self.assertIn("round2", files["feature_proposals"])
        self.assertIsNone(calls[0])
        self.assertIn("at HC1 after round 1: fitur lemah", calls[1])
        self.assertIn(f"Your proposals in round 1: {[s['name'] for s in SPEC]}", calls[1])

    def test_cost_gate_refuse_and_change_limits(self):
        seen = {}

        def retention(settings, df, limits, out_dir, name, correction=None):
            seen["limits"] = limits
            return fake_retention(settings, df, limits, out_dir, name)
        with mock.patch.object(ag, "retention_enrichment", retention):
            r = self.start(agents=["enrichment"], cost_gates=True)
            v = self.gate(r)
            self.assertEqual((v["point"], v["stage"], v["plan"][0]["limits"]), ("cost", "stage3_enrichment", ag.DEFAULT_LIMITS))
            self.assertEqual((v["plan"][0]["loops"], "size" in v["plan"][0]), (1, False))       # fitur saja; program kini di Analytics (S7)
            r = self.answer({"approve": True, "limits": {"enrichment": {"max_tokens": 1234}}})
        self.assertEqual(seen["limits"], {"max_calls": 40, "max_tokens": 1234})
        self.assertEqual(self.gate(r)["point"], "HC1")
        data = pd.read_csv(self.graph.get_state(self.cfg).values["files"]["data"])
        self.assertFalse(set(e.PROGRAM_COLUMNS) & set(data.columns))                         # data tahap 3 tanpa kolom program
        r = self.answer(revise(features=["not_proposed"]))
        self.assertIn("features must list", self.gate(r)["error"])                           # fitur di luar usulan agen ditolak gerbang
        record = json.loads((self.root / "out" / "cost_approvals.jsonl").read_text(encoding="utf-8").splitlines()[0])
        self.assertEqual((record["approve"], record["gate"], record["limits"]["enrichment"]["max_tokens"]), (True, True, 1234))
        with mock.patch.object(ag, "retention_enrichment", retention):
            self.start(thread="t2", agents=["enrichment"], cost_gates=True)
            r = self.answer({"approve": False, "reason": "terlalu mahal"})
        self.assertEqual(r["status"], "stopped_cost_stage3_enrichment")
        self.assertEqual(r["hc_ids"], [])

    def test_no_cost_gate_when_preapproved_and_none_without_agents(self):
        with mock.patch.object(ag, "retention_enrichment", fake_retention):
            r = self.start(agents=["enrichment"])
        self.assertEqual(self.gate(r)["point"], "HC1")
        self.assertFalse(json.loads((self.root / "out" / "cost_approvals.jsonl").read_text(encoding="utf-8"))["gate"])
        r = self.start(thread="t2", cost_gates=True, output_dir=str(self.root / "out2"))
        self.assertEqual(self.gate(r)["point"], "HC1")
        self.assertFalse((self.root / "out2" / "cost_approvals.jsonl").exists())

    def test_agent_failure_stops_flow_after_its_stage(self):
        def broken(*a, **k):
            raise RuntimeError("model down")
        with mock.patch.object(ag, "retention_enrichment", broken):
            r = self.start(agents=["enrichment"])
        self.assertIsNone(self.gate(r))
        self.assertEqual(r["status"], "stopped_agent_failed_stage3_enrichment")
        self.assertNotIn("validation", r)                                         # tahap 4 tidak berjalan
        self.assertEqual(r["agent_results"]["enrichment"]["status"], ag.FAILED)
        self.assertTrue(any("gagal (RuntimeError: model down)" in line for line in r["log"]))
        self.assertIn("alur berhenti karena agen gagal (enrichment)", r["log"][-1])
        r = build_graph(None).invoke(self.state(agents=["validation"]), config={"configurable": {"thread_id": "n"}})
        self.assertEqual(r["status"], "stopped_agent_failed_stage4_validation")
        self.assertTrue(any("no AgentSettings" in line for line in r["log"]))

    def test_service_down_in_either_retention_phase_stops_flow(self):
        for name, summary in [("status", {"status": "stopped: QuotaExceeded"}),
                              ("feature", {"status": "finished", "feature_status": "stopped: QuotaExceeded"}),
                              ("capacity", {"status": "step_limit", "feature_status": "stopped: ServiceUnavailable"})]:
            def retention(settings, df, limits, out_dir, run_name, summary=summary, correction=None):
                s, spec = fake_retention(settings, df, limits, out_dir, run_name)
                return {**s, **summary}, spec
            with self.subTest(name), mock.patch.object(ag, "retention_enrichment", retention):
                r = self.start(thread=name, agents=["enrichment"], output_dir=str(self.root / name))
                self.assertEqual(r["status"], "stopped_agent_failed_stage3_enrichment")

    def test_limit_stops_are_not_failures(self):
        for status in ("step_limit", "stopped: BudgetExceeded", "stopped: no tool call"):
            def retention(settings, df, limits, out_dir, name, status=status, correction=None):
                s, spec = fake_retention(settings, df, limits, out_dir, name)
                return {**s, "status": status, "feature_status": status}, spec
            with self.subTest(status), mock.patch.object(ag, "retention_enrichment", retention):
                r = self.start(thread=status, agents=["enrichment"], output_dir=str(self.root / status.replace(":", "")))
                self.assertEqual(self.gate(r)["point"], "HC1")

    def test_failure_in_stage5_or_6_stops_before_hc2(self):
        down = {"status": "stopped: QuotaExceeded", "steps": 1, "tokens": 0}
        with mock.patch.object(ag, "knowledge_transformation", lambda *a, **k: (dict(down), None)):
            self.start(thread="kt", agents=["knowledge_transformation"])
            r = self.answer(approve())
        self.assertEqual((self.gate(r), r["status"]), (None, "stopped_agent_failed_stage5_knowledge_transformation"))
        self.assertNotIn("HC2", r["decisions"])
        programs_down = {"status": "step_limit", "program_status": "stopped: QuotaExceeded", "steps": 1, "tokens": 0}
        for thread, result in (("an", down), ("an_programs", programs_down)):             # termasuk layanan mati di blok program retensi
            with mock.patch.object(ag, "retention_analytics", lambda *a, result=result, **k: dict(result)), \
                    mock.patch.object(ag, "development_analytics", fake_development):
                self.start(thread=thread, agents=["analytics"], output_dir=str(self.root / thread))
                r = self.answer(approve())
            self.assertEqual((self.gate(r), r["status"]), (None, "stopped_agent_failed_stage6_analytics"), thread)

    def test_kt_agent_graph_used_only_when_it_passes(self):
        def kt(settings, module, df, memory, limits, out_dir, name):
            return {"status": "finished", "steps": 1, "tokens": 1, "passed": module is graph_stage}, (module.REFERENCE_CONFIG if module is graph_stage else None)
        with mock.patch.object(ag, "knowledge_transformation", kt):
            self.start(agents=["knowledge_transformation"])
            r = self.answer(approve())
        g = r["__interrupt__"][0].value
        self.assertIn("agen KT (lulus evaluasi)", g["summary"])
        saved = json.loads(Path(self.graph.get_state(self.cfg).values["graph"]["config_file"]).read_text(encoding="utf-8"))
        self.assertEqual((saved["source"], saved["namespace"]), ("agent", "run_t1"))

    def test_graph_stored_in_neo4j_per_run_and_read_by_stage6(self):
        """Neo4j wajib (keputusan peneliti 2026-12-02): tahap 5 menyimpan graf ke `run_<thread>`, tahap 6 membacanya dan mencocokkan."""
        self.start()
        r = self.answer(approve())
        values = self.graph.get_state(self.cfg).values
        g = values["graph"]
        self.assertEqual((g["namespace"], g["neo4j"]["namespace"]), ("run_t1", "run_t1"))
        self.assertEqual(fake_neo4j.SERVER.namespaces(), {"run_t1": g["nodes"]})
        self.assertEqual((g["neo4j"]["neo4j_nodes"], g["neo4j"]["neo4j_relations"]), (g["nodes"], g["relations"]))
        self.assertIn(f"Graf tersimpan di Neo4j, ruang nama run_t1 ({g['nodes']} node, {g['relations']} relasi)", self.gate(r)["summary"])
        self.assertTrue(any(line.startswith("stage6: graf dibaca dari Neo4j, ruang nama run_t1") and "cocok dengan rakitan" in line for line in values["log"]))
        self.assertNotIn(fake_neo4j.FAKE_SETTINGS["NEO4J_PASSWORD"], json.dumps(values, default=str))     # kredensial tidak masuk state
        self.start(thread="t2")
        self.answer(approve())
        self.assertEqual(set(fake_neo4j.SERVER.namespaces()), {"run_t1", "run_t2"})                         # graf alur sebelumnya tetap

    def test_stage6_reads_the_graph_from_neo4j(self):
        """Analytics menerima graf yang dibaca dari Neo4j, bukan graf rakitan."""
        real = neo4j_store.fetch_graph
        with mock.patch.object(neo4j_store, "fetch_graph", side_effect=real) as fetch:
            self.start()
            self.answer(approve())
        self.assertEqual([c.args[1] for c in fetch.call_args_list], ["run_t1"])

    def test_neo4j_failures_stop_the_flow(self):
        fake_neo4j.SERVER.fail = OSError("connection refused")                                        # sebelum mulai: masukan ditolak
        r = self.start(thread="down")
        self.assertEqual(r["status"], "stopped_invalid_input")
        self.assertTrue(any("Neo4j cannot be reached" in line for line in r["log"]))
        fake_neo4j.SERVER.clear()
        with mock.patch.object(neo4j_store, "settings_from_env", return_value=None):
            r = self.start(thread="missing")
        self.assertTrue(any("NEO4J_URI" in line for line in r["log"]))
        self.start(thread="s5")                                                                       # Neo4j mati sesudah HC1
        fake_neo4j.SERVER.fail = OSError("connection refused")
        r = self.answer(approve())
        self.assertEqual((self.gate(r), r["status"]), (None, "stopped_neo4j_failed_stage5"))
        self.assertTrue(any("graf tidak tersimpan di Neo4j (OSError: connection refused)" in line for line in r["log"]))
        fake_neo4j.SERVER.clear()

        def changed(settings, namespace):                                                            # isi Neo4j berubah sesudah tahap 5
            nodes, rels = neo4j_store.read_graph(fake_neo4j.SERVER.driver("u", "u", "p"), namespace)
            uid = next(iter(nodes))
            nodes[uid]["props"]["value"] = "diubah"
            return nodes, rels
        with mock.patch.object(neo4j_store, "fetch_graph", side_effect=changed):
            self.start(thread="s6")
            r = self.answer(approve())
        self.assertEqual((self.gate(r), r["status"]), (None, "stopped_neo4j_failed_stage6"))
        self.assertTrue(any("GraphMismatch" in line and "1 changed" in line for line in r["log"]))

    def test_analytics_receives_graph_data_with_approved_features_and_request(self):
        seen = {}

        def analytics(settings, data, request, memory, limits, out_dir, name, n):
            seen.update(features=[f["name"] for f in data.feature_spec], request=request, rows=len(data.table), memory=memory, n=n)
            return {"status": "finished", "steps": 2, "tokens": 3, "recommendations": [
                {"phase": "phase_2_6-30", "cluster": "B", "n": 20, "exited": 5, "summary": "Ringkas.", "limits": "Asosiasi.",
                 "recommendations": [{"action": "Tinjau beban kerja", "evidence_columns": ["OverTime"], "reason": "Lembur lebih sering.",
                                      "evidence_model_features": ["OverTime"]}]}]}
        with mock.patch.object(ag, "retention_enrichment", fake_retention), mock.patch.object(ag, "retention_analytics", analytics), \
                mock.patch.object(ag, "development_analytics", fake_development):
            self.start(agents=["enrichment", "analytics"], hr_request={"cluster": "B", "phase": None},
                       memory_path=str(self.root / "memory.jsonl"), sizes={"retention": 12})
            r = self.answer(revise(features=["promotion_stagnation"]))
        self.assertEqual((seen["features"], seen["request"], seen["rows"], seen["n"]), (["promotion_stagnation"], {"cluster": "B", "phase": None}, 60, 12))
        self.assertIsInstance(seen["memory"], Memory)
        text = self.gate(r)["summary"]
        self.assertIn("Tinjau beban kerja [bukti: OverTime] [bukti ini juga fitur model pembentuk cluster: OverTime]", text)
        self.assertIn("phase_2_6-30 | Cluster B | n=20, keluar 5", text)

    def start_at_hc2(self, **kw):
        """Alur dengan Analytics palsu (satu sel Retention, Development tanpa rekomendasi) sampai gerbang HC2."""
        def analytics(settings, data, request, memory, limits, out_dir, name, n):
            return {"status": "finished", "steps": 2, "tokens": 3, "recommendations": [
                {"phase": "phase_2_6-30", "cluster": "B", "summary": "asli"}, {"phase": "phase_1_0-5", "cluster": "C", "summary": "tetap"}]}
        with mock.patch.object(ag, "retention_enrichment", fake_retention), mock.patch.object(ag, "retention_analytics", analytics), \
                mock.patch.object(ag, "development_analytics", fake_development):
            self.start(agents=["enrichment", "analytics"], **kw)
            return self.answer(approve())

    def fake_ask(self, calls):
        """Pengganti qs.ask: fase Retention merevisi sel B, fase Development tidak merevisi apa pun; catatan ditulis seperti qs.ask."""
        from agentic_ds.orchestrator import questions as qs

        def ask(state, analysis, question, settings, tools=None, kind="question"):
            calls.append((analysis, question, kind))
            n = len(qs.asked(state)) + 1
            recs = [{"phase": "phase_2_6-30", "cluster": "B", "summary": f"revisi {n}"}] if analysis == "retention" else []
            record = {"id": f"Q-{n:03d}", "kind": kind, "analysis": analysis, "question": question, "recommendations": recs,
                      "status": "revised" if recs else "no_revision", "calls": 1, "tokens": 10}
            f = qs.questions_path(state)
            f.parent.mkdir(parents=True, exist_ok=True)
            with open(f, "a", encoding="utf-8") as h:
                h.write(json.dumps(record) + "\n")
            return record
        return mock.patch.object(qs, "ask", ask)

    def recommendations(self):
        phases = self.graph.get_state(self.cfg).values["agent_results"]["analytics"]["phases"]
        return [(x["cluster"], x["summary"], x.get("revision")) for x in phases["retention"]["recommendations"]]

    def test_hc2_rework_revises_applies_and_returns_to_hc2(self):
        calls = []
        v = self.gate(self.start_at_hc2())
        self.assertEqual((v["point"], v["phases"], v["options"][2]["available"]), ("HC2", ["retention", "development"], True))
        with self.fake_ask(calls):
            r = self.answer({"decision": "rework", "reason": "perjelas sel B", "phases": ["retention"]})
        v = self.gate(r)
        self.assertEqual(v["point"], "HC2")
        self.assertEqual(calls, [("retention", "perjelas sel B", "revision")])
        self.assertEqual(self.recommendations(), [("B", "revisi 1", "Q-001"), ("C", "tetap", None)])    # revisi langsung dipakai
        self.assertEqual(v["options"][2]["available"], True)                                          # sisa batas masih cukup
        self.assertIn("revisi 1", v["summary"])
        state = self.graph.get_state(self.cfg).values
        self.assertEqual((state["status"], state["decisions"]["HC2"]["phases"]), ("", ["retention"]))
        self.assertTrue(any("hc2_rework retention: Q-001 revised" in line for line in state["log"]))
        r = self.answer(approve())
        self.assertEqual((r["status"], r["hc_ids"][-2:]), ("finished", ["HC2-001", "HC2-002"]))
        self.assertEqual(self.recommendations()[0][1], "revisi 1")                                    # setuju tidak membatalkan revisi
        log = DecisionLog(self.root / "hc.jsonl").all()
        self.assertEqual([e["decision"] for e in log if e["point"] == "HC2"], ["rework", "approve"])
        self.assertIn("agen Analytics diminta merevisi fase retention", log[-2]["impact"])

    def test_hc2_rework_is_limited_by_the_analytics_budget_per_phase(self):
        """Tiap sesi palsu memakai 1 panggilan; dengan batas 3 panggilan per fase, satu fase dapat dikoreksi dua kali."""
        calls = []
        self.start_at_hc2(limits={"analytics": {"max_calls": 3, "max_tokens": 300000}}, max_rounds=1)   # max_rounds tidak membatasi HC2
        with self.fake_ask(calls):
            v = self.gate(self.answer({"decision": "rework", "reason": "lebih rinci"}))
            self.assertEqual([c[0] for c in calls], ["retention", "development"])                    # tanpa phases = semua fase
            self.assertEqual((v["phases"], v["options"][2]["available"]), (["retention", "development"], True))
            v = self.gate(self.answer({"decision": "rework", "reason": "sekali lagi", "phases": ["retention"]}))
            self.assertEqual(self.recommendations()[0][1:], ("revisi 3", "Q-003"))                     # revisi kedua menimpa sel yang sama
            self.assertEqual(v["phases"], ["development"])                                             # sisa batas Retention habis
            self.assertIn("phases must list", self.gate(self.answer({"decision": "rework", "reason": "x", "phases": ["retention"]}))["error"])
            v = self.gate(self.answer({"decision": "rework", "reason": "terakhir", "phases": ["development"]}))
        self.assertEqual((v["phases"], v["options"][2]["available"], v["options"][2]["note"]), ([], False, gates.REWORK_CLOSED["budget"]))
        self.assertIn("rework is not available", self.gate(self.answer({"decision": "rework", "reason": "lagi"}))["error"])
        self.assertEqual(self.answer(approve())["status"], "finished")

    def test_hc2_rework_agent_error_is_logged_and_gate_returns(self):
        from agentic_ds.orchestrator import questions as qs

        def broken(*a, **k):
            raise RuntimeError("model down")
        self.start_at_hc2()
        with mock.patch.object(qs, "ask", broken):
            v = self.gate(self.answer({"decision": "rework", "reason": "perjelas", "phases": ["retention"]}))
        self.assertEqual(v["point"], "HC2")
        self.assertEqual(self.recommendations()[0][1], "asli")
        self.assertTrue(any("agen gagal (RuntimeError: model down)" in line for line in self.graph.get_state(self.cfg).values["log"]))


class TestExternalContext(Base):
    """Fase konteks Enrichment (S4c/S4e) dengan agen konteks sungguhan, klien palsu, dan halaman O*NET dari data uji."""

    PAIRS = {("Sales", "Sales Executive"): "41-4011", ("Research & Development", "Research Scientist"): "19-1042",
             ("Human Resources", "Human Resources"): "13-1071"}

    def setUp(self):
        super().setUp()
        from agentic_ds.stages.stage3_enrichment import external_context as xc
        from tests import test_external_context as tx
        self.xc, self.tx = xc, tx
        self.matches = xc.save_matches(self.root / "matches.json", self.PAIRS, "uji")
        self.fail = ()
        self.settings = ag.AgentSettings(client_factory=self.client, pause=0, fetch=lambda url: tx.fetch(url, self.fail))

    def client(self, name, d, limits):
        if not name.endswith("_context"):
            return FakeProvider([])
        call, good = self.tx.call, self.tx.TestContext.good
        script = [call("list_pairs")]
        for dept, role in self.PAIRS:
            script.append(call("read_context_page", department=dept, job_role=role))
            if onet_code(self.PAIRS[(dept, role)]) in self.fail:
                script.append(call("mark_unavailable", department=dept, job_role=role))
            else:
                script.append(call("record_context", **good(None, dept, role)))
        return FakeProvider(script + [call("finish", summary="Konteks selesai.")])

    def start_context(self, **kw):
        with mock.patch.object(ag, "retention_enrichment", fake_retention):
            return self.start(agents=["enrichment"], matches_file=str(self.matches), **kw)

    def test_context_flow_and_rejection_per_pair_at_hc1(self):
        r = self.start_context()
        v = self.gate(r)
        self.assertEqual([(x["department"], x["job_role"]) for x in v["context"]["records"]], list(self.PAIRS))
        self.assertEqual((v["context_checks"]["records"], v["context_checks"]["issues"]), (3, {}))
        self.assertIn("Konteks eksternal O*NET (pemeriksa kode): 3 dari 3 pasangan tercatat", v["summary"])
        result = self.graph.get_state(self.cfg).values["agent_results"]["enrichment"]
        self.assertEqual((result["context_status"], result["context_records"], result["context_unavailable"]), ("finished", 3, 0))
        self.assertIn("context_status finished", v["summary"])
        r = self.answer(revise(features=[], context_rejected=["Sales|Nope"]))
        self.assertIn("context_rejected must list pairs", self.gate(r)["error"])
        r = self.answer({"decision": "rework", "reason": "x", "context_rejected": ["Sales|Sales Executive"]})
        self.assertIn("only be given at HC1 with decision revise", self.gate(r)["error"])
        r = self.answer(revise(features=[], context_rejected=["Sales|Sales Executive"]))
        self.assertEqual(self.gate(r)["point"], "HC2")
        locked = Path(self.graph.get_state(self.cfg).values["files"]["locked_dir"])
        context = json.loads((locked / lk.CONTEXT_FILE).read_text(encoding="utf-8"))
        self.assertEqual(([x["job_role"] for x in context["records"]], context["rejected_at_hc1"], context["hc_id"]),
                         (["Research Scientist", "Human Resources"], ["Sales|Sales Executive"], "HC1-001"))
        after = hc1_review(self.graph.get_state(self.cfg).values)        # tinjauan sesudah HC1 tetap memuat pasangan yang ditolak
        self.assertEqual([x["job_role"] for x in after["context"]["records"]], [role for _, role in self.PAIRS])
        check = lk.verify(locked)
        self.assertEqual((check["status"], sorted(check["files"])), (lk.MATCH, sorted([lk.DATA_FILE, lk.SPEC_FILE, lk.CONTEXT_FILE])))
        self.assertEqual(check["manifest"]["derived_from"]["matches"]["file"], "matches.json")
        self.assertEqual(check["manifest"]["checks"]["context_issues"], {})
        self.assertIn("konteks ditolak: Sales|Sales Executive", DecisionLog(self.root / "hc.jsonl").all()[0]["impact"])
        r = self.start(thread="f1", mode="from_locked", locked_dir=str(locked), output_dir=str(self.root / "out2"))
        self.assertEqual(len(self.gate(r)["context"]["records"]), 2)                                  # tabel terkunci ikut dibaca

    def test_unreadable_page_is_marked_unavailable(self):
        self.fail = ("19-1042.00",)
        v = self.gate(self.start_context())
        self.assertEqual((len(v["context"]["records"]), v["context"]["unavailable"][0]["reason"]), (2, "HTTP 503"))
        self.assertEqual((v["context_checks"]["unavailable"], v["context_checks"]["issues"]), (["Research & Development|Research Scientist"], {}))

    def test_without_matches_file_the_context_phase_is_skipped(self):
        with mock.patch.object(ag, "retention_enrichment", fake_retention):
            r = self.start(agents=["enrichment"])
        self.assertIsNone(self.gate(r)["context"])
        self.assertTrue(any("konteks eksternal dilewati" in line for line in r["log"]))
        self.assertNotIn("context", r["files"])

    def test_match_table_must_fit_the_data(self):
        self.xc.save_matches(self.matches, dict(list(self.PAIRS.items())[:2]), "uji")
        r = self.start_context()
        self.assertEqual(r["status"], "stopped_invalid_matches")
        self.assertIn("missing", r["log"][-1])
        self.assertTrue(any("matches_file must be an existing file" in p for p in input_problems(self.state(matches_file=str(self.root / "no.json")))))

    def test_context_agent_failure_stops_the_flow(self):
        def broken(name, d, limits):
            if name.endswith("_context"):
                raise RuntimeError("model down")
            return FakeProvider([])
        self.settings = ag.AgentSettings(client_factory=broken, pause=0, fetch=self.tx.fetch)
        r = self.start_context()
        self.assertEqual(r["status"], "stopped_agent_failed_stage3_enrichment")
        result = r["agent_results"]["enrichment"]
        self.assertEqual((result["status"], result["context_status"]), (ag.FAILED, ag.FAILED))
        self.assertIn("model down", result["context_error"])

    def test_merge_context(self):
        base = {"agent": "enrichment", "status": "finished", "steps": 3, "tokens": 10, "feature_status": "finished"}
        m = ag.merge_context(base, {"status": "step_limit", "steps": 2, "tokens": 5, "records": 1, "unavailable": 0, "rejected": 4})
        self.assertEqual({k: m[k] for k in ("status", "steps", "tokens", "context_status", "context_rejected")}, {"status": "step_limit", "steps": 5, "tokens": 15,
                                                                                                              "context_status": "step_limit", "context_rejected": 4})
        self.assertEqual(ag.merge_context(None, {"status": "finished", "steps": 1, "tokens": 1})["status"], "finished")
        self.assertTrue(ag.agent_failed(ag.merge_context(base, {"status": "stopped: QuotaExceeded"})))
        limited = ag.merge_context({**base, "status": "step_limit"}, {"status": "stopped: QuotaExceeded"})       # status gabungan step_limit
        self.assertEqual(limited["status"], "step_limit")
        self.assertTrue(ag.agent_failed(limited))


def onet_code(code):
    from agentic_ds.stages.stage3_enrichment import onet
    return onet.normalize_code(code)


class TestMemoryFromGates(Base):
    def test_human_writes_and_revokes_memory(self):
        path = self.root / "memory.jsonl"
        self.start(memory_path=str(path))
        bound = {"agent": "validation", "dataset": "retention", "category": "other_outlier",
                 "rule": {"kind": "reasonable_upper_bound", "column": "MonthlyIncome", "value": 20000}, "description": "Gaji sampai 20.000 wajar", "decision": "accepted"}
        too_high = {**bound, "rule": {**bound["rule"], "value": 10 ** 9}}
        r = self.answer(approve(memory=[bound, too_high]))
        written = self.graph.get_state(self.cfg).values["memory_written"]
        self.assertEqual([w["accepted"] for w in written], [True, False])
        self.assertIn("exceeds the maximum", written[1]["reason"])
        self.assertEqual(Memory(path).active()[0]["hc_source"], "HC1-001")
        hc2 = self.gate(r)
        self.assertEqual(hc2["memory_entries"], [])                          # memori validation bukan urusan HC2
        kt = {"agent": "kt", "dataset": "retention", "category": "kt_entity", "rule": {"kind": "entity_rejected", "column": "WorkLifeBalance"},
              "description": "Atribut saja", "decision": "rejected"}
        position = {**kt, "rule": {"kind": "entity_rejected", "column": "job_position"}, "description": "Posisi sebagai atribut"}   # kolom tabel masukan graf
        r = self.answer(approve(memory=[kt, position], memory_revoke=[{"id": "M-001", "reason": "salah"}]))
        self.assertEqual([(w["agent"], w["accepted"]) for w in r["memory_written"]], [("validation", True), ("validation", False), ("kt", True), ("kt", True)])
        self.assertEqual(r["memory_written"][2]["hc_source"], "HC2-001")
        self.assertFalse(r["memory_revoked"][0]["revoked"])                 # M-001 milik validation, tidak dapat dicabut di HC2
        v = self.gate(self.start(thread="t2", memory_path=str(path)))
        self.assertEqual([e["id"] for e in v["memory_entries"]], ["M-001"])
        r = self.answer(approve(memory_revoke=[{"id": "M-001", "reason": "tidak berlaku"}]))
        self.assertTrue(self.graph.get_state(self.cfg).values["memory_revoked"][-1]["revoked"])
        self.assertEqual([e["id"] for e in Memory(path).active()], ["M-002", "M-003"])

    def test_development_memory_from_hc2_applies_to_next_run(self):
        path, seen = self.root / "memory.jsonl", []

        def development(settings, data, limits, out_dir, name, memory=None):
            seen.append((data.stagnation, data.stagnation_memory, memory is not None))
            return fake_development(settings, data, limits, out_dir, name, memory)
        stagnation = {"agent": "analytics", "dataset": "development", "category": "development_stagnation",
                      "rule": {"kind": "stagnation_threshold", "column": "YearsInCurrentRole", "value": 5}, "description": "Peran 5 tahun", "decision": "accepted"}
        too_wide = {**stagnation, "rule": {**stagnation["rule"], "value": 1}}                                  # di bawah rentang 2-15
        with mock.patch.object(ag, "retention_analytics", lambda *a, **k: {"status": "finished", "steps": 1, "tokens": 1}), \
                mock.patch.object(ag, "development_analytics", development):
            self.start(agents=["analytics"], memory_path=str(path))
            self.answer(approve())
            r = self.answer(approve(memory=[stagnation, too_wide]))
            self.assertEqual([w["accepted"] for w in r["memory_written"]], [True, False])
            self.assertIn("from 2 to 15", r["memory_written"][1]["reason"])                                  # pemeriksa fase Development, bukan Retention
            self.start(thread="t2", agents=["analytics"], memory_path=str(path), output_dir=str(self.root / "out2"))
            self.assertEqual([e["id"] for e in self.gate(self.answer(approve()))["memory_entries"]], ["M-001"])
        self.assertEqual(seen, [(an_dev.STAGNATION, [], True), ({"YearsSinceLastPromotion": 3, "YearsInCurrentRole": 5}, ["M-001"], True)])

    def test_memory_off(self):
        self.start()
        entry = {"agent": "validation", "dataset": "retention", "category": "other_outlier", "rule": {"kind": "reasonable_upper_bound"},
                 "description": "x", "decision": "accepted"}
        self.answer(approve(memory=[entry]))
        self.assertIn("memory is off", self.graph.get_state(self.cfg).values["memory_written"][0]["reason"])


class TestHelpers(unittest.TestCase):
    def test_keep_summary_and_simple(self):
        with tempfile.TemporaryDirectory() as t:
            r = ag.keep_summary({}, "x" * 2000, Path(t), "a")
            self.assertEqual(Path(r["summary_file"]).read_text(encoding="utf-8"), "x" * 2000)
            self.assertIn("full text in", r["summary"])
            self.assertLess(len(r["summary"]), 1700)
            short = Path(t) / "agent_summary_b.txt"                               # ringkasan pendek juga ditulis, tidak dipotong
            self.assertEqual(ag.keep_summary({}, "pendek", Path(t), "b"), {"summary": "pendek", "summary_file": str(short)})
            self.assertEqual(short.read_text(encoding="utf-8"), "pendek")
            self.assertEqual(ag.keep_summary({}, None, Path(t), "c")["summary"], "")
            self.assertEqual((Path(t) / "agent_summary_c.txt").read_text(encoding="utf-8"), "")
        import numpy as np
        self.assertEqual(ag.simple({"a": np.int64(3), "b": (1, 2), "c": {"d": np.float64(0.5)}}), {"a": 3, "b": [1, 2], "c": {"d": 0.5}})
        self.assertEqual(ag.limits_for({"limits": {"x": {"max_calls": 3}}}, "x"), {"max_calls": 3, "max_tokens": 300_000})
        self.assertEqual(ag.size_for({"sizes": {"retention": 9}}, "retention"), 9)
        self.assertEqual(ag.size_for({}, "retention"), 30)

    def test_lock_never_overwrites(self):
        with tempfile.TemporaryDirectory() as t:
            df = pd.DataFrame({"EmployeeNumber": [1]})
            hc = {"id": "HC1-001", "decision": "approve", "reason": ""}
            lk.lock(t, df, hc=hc, thread="x", round_=1, derived_from={}, checks={})
            self.assertEqual(sorted(p.name for p in Path(t).iterdir()), sorted([lk.DATA_FILE, lk.SPEC_FILE, lk.MANIFEST_FILE]))
            with self.assertRaises(FileExistsError):
                lk.lock(t, df.assign(EmployeeNumber=2), hc=hc, thread="x", round_=1, derived_from={}, checks={})
            (Path(t) / lk.SPEC_FILE).unlink()
            self.assertEqual(lk.verify(t)["status"], lk.MISSING)

    def test_analytics_phases_combined(self):
        ok = {"agent": "analytics", "phase": "retention", "status": "finished", "steps": 3, "calls": 3, "tokens": 30, "memory_applied": 1,
              "observations": ["M-002"]}
        late = {"agent": "analytics", "phase": "development", "status": "step_limit", "steps": 2, "calls": 2, "tokens": 20, "memory_applied": 2,
                "observations": ["M-004", "M-005"]}
        c = analytics_stage.combine_phases({"retention": ok, "development": late})
        self.assertEqual(c["observations"], ["M-002", "M-004", "M-005"])
        self.assertEqual(analytics_stage.combine_phases({"retention": {**ok, "observations": None}})["observations"], [])
        self.assertEqual({k: c[k] for k in ("agent", "status", "steps", "calls", "tokens", "memory_applied")},
                         {"agent": "analytics", "status": "step_limit", "steps": 5, "calls": 5, "tokens": 50, "memory_applied": 3})
        self.assertEqual(c["phases"]["retention"], ok)                                   # hasil tiap fase tetap utuh
        self.assertFalse(ag.agent_failed(c))
        down = {**late, "status": "stopped: QuotaExceeded"}
        self.assertTrue(ag.agent_failed(analytics_stage.combine_phases({"retention": ok, "development": down})))   # layanan mati di satu fase
        self.assertTrue(ag.agent_failed(analytics_stage.combine_phases({"retention": late, "development": down})))  # status gabungan step_limit, fase kedua mati
        failed = analytics_stage.combine_phases({"retention": {"agent": "analytics", "status": ag.FAILED, "error": "x"}, "development": ok})
        self.assertEqual((failed["status"], failed["memory_applied"]), (ag.FAILED, 1))
        self.assertIsNone(analytics_stage.combine_phases({"retention": {"status": "finished"}})["memory_applied"])
        self.assertEqual(analytics_stage.phase_result({"analytics": c}, "development"), late)
        self.assertIsNone(analytics_stage.phase_result({}, "retention"))
        text = gate_text({"agent_results": {"analytics": c}}, "HC2")
        self.assertIn("Agen analytics fase retention: finished", text)
        self.assertIn("Agen analytics fase development: step_limit", text)

    def test_gate_text_marks_agent_reports(self):
        state = {"validation": {}, "agent_results": {"validation": {"agent": "validation", "status": "finished", "steps": 2, "tokens": 9,
                                                                              "findings": 1, "findings_by_category": {"tenure_logic": 1}, "summary": "Data siap."}}}
        text = gate_text(state, "HC1")
        self.assertIn("Validation: tidak ada data.\n\nAgen validation: finished", text)               # satu bagian per paragraf
        self.assertIn("findings 1", text)
        self.assertIn("{'tenure_logic': 1}", text)
        self.assertIn("dilaporkan agen, belum diverifikasi manusia): Data siap.", text)
        self.assertNotIn("Data siap.", gate_text(state, "HC2"))
        self.assertNotIn("Batasan umum", text)
        self.assertIn("Batasan umum rekomendasi (dari kode): Semua rekomendasi menunjukkan asosiasi", gate_text(state, "HC2"))

    def test_gate_text_shows_observations_of_this_run(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        mem = Memory(root / "m.jsonl")
        for agent, text in (("analytics", "lama, alur lain"), ("knowledge_transformation", "level terlalu sedikit"), ("analytics", "sel D besar"),
                            ("analytics", "posisi kecil")):
            mem.record_observation(agent=agent, dataset="retention", text=text)
        phases = {"retention": {"agent": "analytics", "phase": "retention", "status": "finished", "steps": 1, "tokens": 1, "observations": ["M-003"]},
                  "development": {"agent": "analytics", "phase": "development", "status": "finished", "steps": 1, "tokens": 1, "observations": ["M-004", "M-099"]}}
        results = {"knowledge_transformation": {"agent": "knowledge_transformation", "status": "finished", "steps": 1, "tokens": 1, "observations": ["M-002"]},
                   "analytics": analytics_stage.combine_phases(phases)}
        text = gate_text({"agent_results": results, "memory_path": str(root / "m.jsonl")}, "HC2")
        self.assertIn("Observasi agen pada alur ini", text)
        self.assertIn("\n- [M-002] knowledge_transformation/retention: level terlalu sedikit\n- [M-003] analytics/retention: sel D besar\n- [M-004] analytics/retention: posisi kecil", text)
        self.assertNotIn("alur lain", text)
        self.assertNotIn("M-099", text)                                                     # id tanpa baris di berkas memori ini dilewati
        self.assertNotIn("Observasi agen", gate_text({"agent_results": results}, "HC2"))                      # memori mati
        self.assertNotIn("Observasi agen", gate_text({"agent_results": results, "memory_path": str(root / "m.jsonl")}, "HC1"))
        quiet = {"analytics": {"agent": "analytics", "status": "finished", "steps": 1, "tokens": 1, "observations": []}}
        self.assertNotIn("Observasi agen", gate_text({"agent_results": quiet, "memory_path": str(root / "m.jsonl")}, "HC2"))

    def test_gate_text_shows_every_recommendation(self):
        """HC2 2026-12-01 memotong teks di 60.000 karakter sehingga hanya 8 dari 20 rekomendasi individu tampil."""
        recs = [{"level": "individual", "subject": i, "summary": "x" * 4000, "recommendations": [], "limits": "Asosiasi.", "program": "targeted_training"}
                for i in range(20)]
        result = {"agent": "analytics", "status": "finished", "steps": 1, "tokens": 1, "recommendations": recs}
        text = gate_text({"agent_results": {"analytics": result}}, "HC2")
        self.assertGreater(len(text), 60_000)
        self.assertEqual(text.count("[individual "), 20)
        self.assertIn("\n- [individual 19]", text)
        self.assertNotIn("truncated", text)

    def test_gate_text_one_line_per_item(self):
        cell = {"phase": "phase_1_0-5", "cluster": "B", "n": 20, "exited": 5, "summary": "Lembur menonjol.", "limits": "Sel kecil.",
                "recommendations": [{"action": "Tinjau beban kerja", "evidence_columns": ["OverTime"], "reason": "Lembur 0.6."},
                                    {"action": "Dialog atasan", "evidence_columns": ["JobSatisfaction"], "reason": "Kepuasan 2.1."}]}
        result = {"agent": "analytics", "status": "finished", "steps": 1, "tokens": 1, "recommendations": [cell]}
        text = gate_text({"agent_results": {"analytics": result}}, "HC2")
        self.assertIn("\n- [phase_1_0-5 | Cluster B | n=20, keluar 5] Lembur menonjol.\n    1. Tinjau beban kerja [bukti: OverTime] Lembur 0.6."
                      "\n    2. Dialog atasan [bukti: JobSatisfaction] Kepuasan 2.1.\n    Batas: Sel kecil.", text)

    def test_gate_text_lists_retention_program_file_only(self):
        """Putaran 2026-12-04: fase Development kini juga punya `program_file` dengan kolom lain; HC2 galat KeyError saat membacanya."""
        with tempfile.TemporaryDirectory() as tmp:
            ret, dev = Path(tmp) / "r.csv", Path(tmp) / "d.csv"
            pd.DataFrame([{"EmployeeNumber": 5, "recommended_retention_program": "workload_review", "supporting_program": None,
                           "program_reason": "OverTime Yes."}]).to_csv(ret, index=False)
            pd.DataFrame([{"EmployeeNumber": 7, "development_program": "targeted_training"}]).to_csv(dev, index=False)
            phase = lambda name, f: {"agent": "analytics", "phase": name, "status": "finished", "steps": 1, "tokens": 1, "program_file": str(f)}
            results = {"analytics": {"agent": "analytics", "status": "finished", "phases": {"retention": phase("retention", ret), "development": phase("development", dev)}}}
            text = gate_text({"agent_results": results}, "HC2")
        self.assertIn("\n- 5: workload_review (OverTime Yes.)", text)
        self.assertEqual(text.count("Program retensi per karyawan"), 1)


def kt_script(cfg):
    from tests.test_kt_agent import config_args
    call = lambda name, **args: {"name": name, "args": args}
    return [Response(tool_calls=[call("propose_config", **config_args(cfg))]), Response(tool_calls=[call("assemble_graph")]),
            Response(tool_calls=[call("evaluate_graph")]), Response(tool_calls=[call("finish", summary="Graf lulus.")])]


class TestAgentWiring(Base):
    """Agen sungguhan dengan klien palsu: memastikan argumen dan ringkasan cocok dengan kode tahap."""

    def test_kt_agent_from_flow(self):
        self.settings = ag.AgentSettings(client_factory=lambda name, d, limits: FakeProvider(kt_script(graph_stage.REFERENCE_CONFIG)), pause=0)
        self.start(agents=["knowledge_transformation"])
        r = self.answer(approve())
        result = self.graph.get_state(self.cfg).values["agent_results"]["knowledge_transformation"]
        self.assertEqual((result["status"], result["passed"]), ("finished", True), result)
        self.assertEqual(self.graph.get_state(self.cfg).values["graph"]["source"], "agent")
        self.assertIn("Graf lulus.", self.gate(r)["summary"])

    def test_validation_and_analytics_agents_finish(self):
        finish = lambda: FakeProvider([Response(tool_calls=[{"name": "finish", "args": {"summary": "Selesai."}}])])
        self.settings = ag.AgentSettings(client_factory=lambda name, d, limits: finish(), pause=0)
        self.start(agents=["validation", "analytics"])
        results = self.graph.get_state(self.cfg).values["agent_results"]
        self.assertEqual((results["validation"]["status"], results["validation"]["findings"]), ("finished", 0))
        r = self.answer(approve())
        agent = self.graph.get_state(self.cfg).values["agent_results"]["analytics"]
        a, dev = agent["phases"]["retention"], agent["phases"]["development"]
        self.assertEqual(list(agent["phases"]), ["retention", "development"])                      # urutan fase
        self.assertEqual((agent["status"], agent["steps"], a["phase"], dev["phase"]), ("finished", a["steps"] + dev["steps"], "retention", "development"))
        self.assertEqual((dev["status"], dev["recommendations"], dev["priority_counts"]["high"] + dev["priority_counts"]["medium"] + dev["priority_counts"]["low"]),
                         ("finished", [], 60))
        self.assertEqual((a["status"], a["clusters_formed"], a["recommendations"], a["risk_file"]), ("finished", False, [], None), a)

    def test_enrichment_agent_runs_feature_phase(self):
        seen = []

        def factory(name, d, limits):
            seen.append((name, limits))
            return FakeProvider([Response(text="tidak memanggil alat")] * 2)       # agen berhenti sendiri setelah dua langkah tanpa alat
        self.settings = ag.AgentSettings(client_factory=factory, pause=0)
        r = self.start(agents=["enrichment"], limits={"enrichment": {"max_calls": 7}})
        a = self.graph.get_state(self.cfg).values["agent_results"]["enrichment"]
        self.assertEqual((a["status"], a["feature_status"], a["proposals"], a["steps"]), ("stopped: no tool call", "stopped: no tool call", 0, 2), a)
        self.assertNotIn("program_status", a)
        self.assertEqual(seen, [("round1_features", {"max_calls": 7, "max_tokens": 300_000})])
        self.assertTrue((self.root / "out" / "round1" / "stage3_enrichment" / "agent" / "features_round1.json").is_file())
        self.assertEqual(self.gate(r)["feature_proposals"], [])
        self.assertIn("feature_status stopped: no tool call", self.gate(r)["summary"])

    def program_tools(self, clusters):
        """Alat Retention tiruan: tabel karyawan dari raw data uji, skor menurun menurut urutan baris."""
        from types import SimpleNamespace
        table = e.enrich_rules(pd.read_csv(self.root / "raw" / "source" / loader.FILE_NAME))
        return SimpleNamespace(d=SimpleNamespace(table=table), scores={"m": np.linspace(0.99, 0.01, len(table))}, clusters=pd.Series(clusters),
                               cluster_settings={"model": "m", "performance": "PerformanceRating"})

    def test_retention_programs_for_top_risk_b_and_c(self):
        seen = []

        def factory(name, d, limits):
            seen.append((name, limits))
            return FakeProvider([Response(text="diam", input_tokens=10)] * 2)
        settings = ag.AgentSettings(client_factory=factory, pause=0)
        t = self.program_tools(["A", "B", "C", "D"] * 15)                              # B dan C = baris ke-2 dan ke-3 tiap empat baris
        out = self.root / "an"
        s = ag.retention_programs(settings, t, 31, {"max_calls": 5, "max_tokens": 20}, out, "round1_retention")
        self.assertEqual((s["requested"], s["recommended"], s["program_status"], s["program_tokens"]), (30, 0, "stopped: no tool call", 20), s)
        self.assertEqual(seen, [("round1_retention_programs_b00", {"max_calls": 5, "max_tokens": 20})])
        saved = json.loads((out / "programs" / "result_round1_retention_programs_b00.json").read_text(encoding="utf-8"))
        ids = list(t.d.table["EmployeeNumber"])
        self.assertEqual(saved["block_ids"], [ids[i] for i in range(60) if i % 4 in (1, 2)])        # urut risiko, hanya B dan C
        self.assertEqual(list(pd.read_csv(s["program_file"]).columns), ["EmployeeNumber", *e.PROGRAM_COLUMNS, "main_program_basis", "supporting_program_basis",
                                                                         "retention_focus"])
        s = ag.retention_programs(settings, self.program_tools(["B"] * 60), 60, {"max_calls": 5, "max_tokens": 20}, self.root / "an2", "r")
        self.assertEqual((s["requested"], s["program_tokens"], s["program_status"]), (60, 40, "stopped: no tool call"))   # dua blok, batas total = batas x blok

    def test_retention_phase_programs_need_clusters_and_no_hr_request(self):
        from types import SimpleNamespace
        from agentic_ds.stages.stage6_analytics import retention as an
        t = self.program_tools(["B"] * 60)
        t.__dict__.update(cluster_features=[], recommendations={}, evidence={}, rejections=[], rejected_recommendations=[],
                          hc2_requests=[], memory_log=[], observations=["M-009"], summary="Selesai.",
                          model_metrics={"lain": {"roc_auc": 0.7}, "m": {"roc_auc": 0.8}},
                          results={("m", "none", "fixed_0.5", ()): {"summary": {"roc_auc": 0.8}}, ("lain", "none", "fixed_0.5", ()): {"summary": {"roc_auc": 0.7}}})
        meta = {"status": "finished", "steps": 3, "calls": 3, "tokens": 100}
        calls = []
        for folder in ("a", "b"):
            (self.root / folder).mkdir()                                                           # dibuat run_safely di alur

        def programs(settings, tools, n, limits, out_dir, name):
            calls.append(n)
            return {"program_status": "finished", "requested": n, "recommended": n, "program_steps": 4, "program_tokens": 50}
        with mock.patch.object(an, "run_agent", return_value=(t, meta)), mock.patch.object(ag, "retention_programs", programs):
            s = ag.retention_analytics(self.settings, None, None, None, ag.DEFAULT_LIMITS, self.root / "a", "r")
            self.assertEqual((calls, s["steps"], s["tokens"], s["requested"], s["status"], s["observations"]), ([30], 7, 150, 30, "finished", ["M-009"]))   # n bawaan 30
            self.assertEqual((s["loop_calls"], s["loop_tokens"]), (3, 100))                         # loop utama saja, tanpa program
            self.assertEqual(s["cluster_model_metrics"], {"roc_auc": 0.8})
            self.assertEqual(s["model_results"], [{"roc_auc": 0.8}, {"roc_auc": 0.7}])                  # semua konfigurasi yang dilatih                       # metrik model pembentuk cluster, bukan model lain
            s = ag.retention_analytics(self.settings, None, {"cluster": "B", "phase": None}, None, ag.DEFAULT_LIMITS, self.root / "b", "r", 12)
        self.assertEqual((calls, s["program_status"], s["tokens"]), ([30], "skipped: HR request", 100))

    def test_observation_ids_reach_agent_results(self):
        """Id observasi dari alat KT dan fase Development ikut di hasil agen (dipakai Feedback untuk menandai observasi alur ini)."""
        from types import SimpleNamespace
        from agentic_ds.stages.stage6_analytics import development as dev
        meta = {"status": "finished", "steps": 1, "calls": 1, "tokens": 10}
        kt_tools = SimpleNamespace(evaluation=None, cfg=None, nodes=None, rels=None, rejections=[], memory_log=[],
                                   observations=["M-003"], summary="s")
        module = SimpleNamespace(run_agent=lambda *a, **k: (kt_tools, meta))
        summary, cfg = ag.knowledge_transformation(self.settings, module, None, None, ag.DEFAULT_LIMITS, self.root, "kt")
        self.assertEqual((summary["observations"], cfg), (["M-003"], None))
        dev_tools = SimpleNamespace(position_recommendations={}, rejections=[], rejected_recommendations=[],
                                    hc2_requests=[], memory_log=[], observations=["M-007"], summary="s", min_position=8)
        data = SimpleNamespace(table=pd.DataFrame({"priority": ["high", "low"]}), stagnation={})
        blocks = {"status": "finished", "requested": 1, "file": None, "recommendations": {}, "steps": 2, "tokens": 5, "rejected_recommendations": 0,
                  "guardrail_rejections": 0, "memory_applied": 0, "observations": ["M-008"], "counts": {}}
        with mock.patch.object(dev, "run_agent", return_value=(dev_tools, meta)), mock.patch.object(ag, "development_programs", return_value=blocks):
            s = ag.development_analytics(self.settings, data, ag.DEFAULT_LIMITS, self.root, "d")
        self.assertEqual((s["observations"], s["steps"], s["tokens"], s["min_position"]), (["M-007", "M-008"], 3, 15, 8))   # loop posisi + blok individu
        self.assertEqual((s["loop_calls"], s["loop_tokens"]), (1, 10))                              # loop posisi saja

    def test_retention_phase_skips_programs_without_clusters(self):
        finish = lambda: FakeProvider([Response(tool_calls=[{"name": "finish", "args": {"summary": "Selesai."}}])])
        self.settings = ag.AgentSettings(client_factory=lambda name, d, limits: finish(), pause=0)
        self.start(agents=["analytics"], cost_gates=True)
        r = self.answer(approve())                                                          # HC1; tahap 3-5 tanpa agen: tanpa gerbang biaya
        v = self.gate(r)
        self.assertEqual((v["stage"], v["plan"][0]["size"], v["plan"][0]["loops"]), ("stage6_analytics", 30, 5))     # 2 fase + 1 blok program + 2 blok individu
        self.answer({"approve": True})
        a = self.graph.get_state(self.cfg).values["agent_results"]["analytics"]["phases"]["retention"]
        self.assertEqual((a["status"], a["program_status"]), ("finished", "skipped: no clusters"))

    def test_hr_request_sets_analytics_goal(self):
        clients = {}

        def factory(name, d, limits):
            clients[name] = FakeProvider([Response(tool_calls=[{"name": "finish", "args": {"summary": "Selesai."}}])])
            return clients[name]
        self.settings = ag.AgentSettings(client_factory=factory, pause=0)
        self.start(agents=["analytics"], hr_request={"cluster": "C", "phase": "phase_2_6-30"})
        self.answer(approve())
        self.assertIn("HR asks for Cluster C in phase_2_6-30", clients["round1_retention"].prompts[0])

    def test_employee_risk_table(self):
        from types import SimpleNamespace
        table = pd.DataFrame({"EmployeeNumber": [7, 3, 5], "PerformanceRating": [4, 3, 3], "career_phase": ["p1", "p2", "p2"], "Attrition": ["Yes", "No", "No"]})
        t = SimpleNamespace(d=SimpleNamespace(table=table), scores={"m": [0.2, 0.9, 0.9]}, clusters=pd.Series(["A", "B", "B"]),
                            cluster_settings={"model": "m", "performance": "PerformanceRating"})
        d = ag.employee_risk_table(t)
        self.assertEqual(list(d.columns), ["rank", "EmployeeNumber", "risk_score", "cluster", "PerformanceRating", "career_phase"])
        self.assertEqual(list(d["EmployeeNumber"]), [3, 5, 7])              # skor sama diurutkan menurut id
        self.assertEqual(list(d["rank"]), [1, 2, 3])


class TestCli(Base):
    def setUp(self):
        super().setUp()
        import importlib.util
        spec = importlib.util.spec_from_file_location("run_orchestrator", Path(__file__).resolve().parents[1] / "scripts" / "run_orchestrator.py")
        self.cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.cli)
        self.shown = []

    def args(self, *extra):
        return ["--raw-dir", str(self.root / "raw"), "--output", str(self.root / "out"), "--hc-log", str(self.root / "hc.jsonl"),
                "--hc-kind", "manual_test", *extra]

    def run_cli(self, answers, *extra):
        queue = list(answers)

        def ask(prompt):
            if not queue:
                raise EOFError
            return queue.pop(0)
        return self.cli.main(self.args(*extra), ask=ask, show=self.shown.append)

    def test_two_gates_answered(self):
        self.assertEqual(self.run_cli(["approve", "", "", "revise", "arah", ""]), 0)
        self.assertIn("Status akhir: finished", "\n".join(self.shown))
        self.assertEqual([e["decision"] for e in DecisionLog(self.root / "hc.jsonl").all()], ["approve", "revise"])

    def test_no_input_stops_without_decision(self):
        self.assertEqual(self.run_cli([]), self.cli.GATE_STOP_CODE)
        self.assertIn("tidak ada keputusan yang dicatat", self.shown[-1])
        self.assertEqual(DecisionLog(self.root / "hc.jsonl").all(), [])

    def test_resume_after_node_error_continues_from_failed_node(self):
        from agentic_ds.orchestrator import graph as orchestrator_graph
        original, failures = orchestrator_graph.gate_text, []

        def failing_once(state, point):
            if point == "HC2" and not failures:
                failures.append(point)
                raise KeyError("gate text failed")
            return original(state, point)
        db = str(self.root / "cp.sqlite")
        with mock.patch.object(orchestrator_graph, "gate_text", failing_once):
            with self.assertRaises(KeyError):
                self.run_cli(["approve", "", ""], "--thread", "t1", "--sqlite", db)
            self.assertIn(f"lanjutkan dengan --thread t1 --sqlite {db}", self.shown[-1])
            self.assertEqual(self.run_cli(["revise", "arah", ""], "--thread", "t1", "--sqlite", db), 0)
        text = "\n".join(self.shown)
        self.assertIn("Melanjutkan thread t1 dari node hc2", text)
        self.assertIn("Status akhir: finished", text)
        self.assertEqual([e["decision"] for e in DecisionLog(self.root / "hc.jsonl").all()], ["approve", "revise"])   # HC1 tidak diulang

    def test_finished_thread_is_not_restarted(self):
        db = str(self.root / "cp.sqlite")
        self.assertEqual(self.run_cli(["approve", "", "", "approve", "", ""], "--thread", "t2", "--sqlite", db), 0)
        self.shown.clear()
        self.assertEqual(self.run_cli(["approve", "", "", "approve", "", ""], "--thread", "t2", "--sqlite", db), 2)
        self.assertIn("sudah selesai", self.shown[-1])
        self.assertEqual(len(DecisionLog(self.root / "hc.jsonl").all()), 2)

    def test_agents_need_cost_approval(self):
        with mock.patch.dict(os.environ, {"LLM_BASE_URL": "http://x/v1"}):
            self.assertEqual(self.run_cli([], "--agents", "knowledge_transformation", "--model", "m", "--limit", "knowledge_transformation=3,900"), 0)
        text = "\n".join(self.shown)
        self.assertIn("http://x/v1 / m", text)
        self.assertIn("knowledge_transformation (3 panggilan, 900 token per loop x 1 loop)", text)
        self.assertIn("plafon total   : 3 panggilan, 900 token", text)
        self.assertIn("hanya rencana", text)
        state = {"cost_gates": False, "agents": ["enrichment", "analytics"], "limits": {"enrichment": {"max_calls": 2, "max_tokens": 10}},
                 "sizes": {"retention": 31}, "matches_file": "m.json"}
        plan = self.cli.plan_text(state, "http://x/v1", "m")
        self.assertIn("enrichment (2 panggilan, 10 token per loop x 2 loop)", plan)               # fitur + konteks
        self.assertIn("analytics (40 panggilan, 300000 token per loop x 6 loop, 31 karyawan)", plan)   # 2 fase + 2 blok program + 2 blok individu
        self.assertIn("plafon total   : 244 panggilan, 1800020 token", plan)
        self.assertIn("enrichment (2 panggilan, 10 token per loop x 1 loop)", self.cli.plan_text({**state, "matches_file": None}, "u", "m"))
        self.assertFalse((self.root / "out").exists())
        with self.assertRaises(SystemExit):
            self.run_cli([], "--agents", "knowledge_transformation", "--limit", "knowledge_transformation=3")

    def test_hc1_features_from_prompts(self):
        v = {"point": "HC1", "question": "q", "summary": "s",
             "feature_proposals": [{"name": "a", "formula": "x", "theory": "t"}, {"name": "b", "formula": "y", "theory": "t"}]}
        answers = iter(["approve", "", ""])
        self.assertEqual(self.cli.answer_hc(v, lambda p: next(answers), self.shown.append), {"decision": "approve", "reason": ""})   # setuju: semua fitur
        answers = iter(["revise", "satu saja", "a", ""])
        a = self.cli.answer_hc({**v, "options": gates.gate_options("HC1", "rounds"), "waiting_note": gates.WAITING_NOTE},
                               lambda p: next(answers), self.shown.append)
        self.assertEqual(a, {"decision": "revise", "reason": "satu saja", "features": ["a"]})
        self.assertIn(f"  rework = koreksi: {gates.DECISION_HELP['HC1']['rework']} (tidak tersedia: {gates.REWORK_CLOSED['rounds']})", self.shown)
        self.assertIn("  " + gates.WAITING_NOTE, self.shown)
        record = {"department": "Sales", "job_role": "Manager", "occupation_code": "11-2022.00", "occupation_title": "Sales Managers", "market_trend": "rising",
                  "key_competencies": [{"item": "Sales and Marketing"}], "typical_next_roles": [{"item": "Marketing Managers"}]}
        answers = iter(["revise", "konteks salah", "Sales|Manager", ""])
        a = self.cli.answer_hc({"point": "HC1", "question": "q", "summary": "s", "context": {"records": [record]}}, lambda p: next(answers), self.shown.append)
        self.assertEqual(a, {"decision": "revise", "reason": "konteks salah", "context_rejected": ["Sales|Manager"]})
        answers = iter(["rework", "perjelas", "development", ""])
        a = self.cli.answer_hc({"point": "HC2", "question": "q", "summary": "s", "phases": ["retention", "development"]}, lambda p: next(answers), self.shown.append)
        self.assertEqual(a, {"decision": "rework", "reason": "perjelas", "phases": ["development"]})
        self.assertTrue(any("konteks Sales|Manager: 11-2022.00 Sales Managers | tren rising" in line for line in self.shown))
        answers = iter(["n", "mahal"])
        self.assertEqual(self.cli.answer_cost({"stage": "s", "plan": [], "tokens_used_so_far": 0}, lambda p: next(answers), self.shown.append),
                         {"approve": False, "reason": "mahal"})
        answers = iter(["y", '{"limits": {"knowledge_transformation": {"max_calls": 2}}}'])
        self.assertEqual(self.cli.answer_cost({"stage": "s", "plan": [], "tokens_used_so_far": 0}, lambda p: next(answers), self.shown.append),
                         {"approve": True, "limits": {"knowledge_transformation": {"max_calls": 2}}})


if __name__ == "__main__":
    unittest.main()
