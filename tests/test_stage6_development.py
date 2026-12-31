"""Uji fase Development Analytics Agent (stage6_analytics/development.py) dengan data sintetis dan klien palsu."""
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from agentic_ds.common.llm import Response
from tests.fake_llm import FakeProvider
from agentic_ds.stages.stage3_enrichment import enrichment as e
from agentic_ds.stages.stage5_knowledge_transformation import graph as G
from agentic_ds.stages.stage6_analytics import development as D
from tests.test_stage4_validation import preprocessed
from tests.test_stage5 import reference_graph

ROLES = {"Sales": "Sales Executive", "Research & Development": "Research Scientist", "Human Resources": "Human Resources"}
CONTEXT = {"records": [{"department": "Sales", "job_role": "Sales Executive", "occupation_code": "41-4011.00", "occupation_title": "Sales Reps",
                        "market_trend": "stable", "projected_growth": "Slower than average (1% to 2%)",
                        "key_competencies": [{"item": "Sales and Marketing"}, {"item": "Customer and Personal Service"}],
                        "typical_next_roles": [{"item": "Sales Managers"}], "training_types": [{"category": "sales_customer"}],
                        "typical_education": {"item": "Bachelor"}, "source_url": "https://www.onetonline.org/link/summary/41-4011.00",
                        "retrieved_date": "2026-11-28"}]}


def frame():
    d = preprocessed()
    i = pd.Series(range(len(d)))
    d = d.assign(JobRole=d["Department"].map(ROLES), TrainingTimesLastYear=i % 5, YearsSinceLastPromotion=i % 6, YearsInCurrentRole=i % 9,
                 JobLevel=1 + i % 3, TotalWorkingYears=5 + i % 10, YearsWithCurrManager=i % 4)
    return G.graph_table(e.enrich(d), CONTEXT)


DF = frame()
NODES, RELS = reference_graph(DF)


def call(name, **args):
    return Response(tool_calls=[{"name": name, "args": args}])


def item(columns, reason="Sesuai bukti posisi ini.", action="Rencanakan pelatihan terarah"):
    return {"action": action, "evidence_columns": columns, "reason": reason}


class TestData(unittest.TestCase):
    def test_priority_rule(self):
        t = pd.DataFrame({"training_gap": [1, 1, 0, 0, 2, 1], "YearsSinceLastPromotion": [3, 0, 3, 0, 2, 2], "YearsInCurrentRole": [0, 7, 0, 0, 6, 7]})
        self.assertEqual(list(D.priority(t)), ["high", "high", "medium", "low", "medium", "high"])
        self.assertEqual(list(D.priority(t, {"YearsSinceLastPromotion": 2, "YearsInCurrentRole": 99})), ["high", "medium", "medium", "low", "high", "high"])
        self.assertEqual(D.STAGNATION, {"YearsSinceLastPromotion": 3, "YearsInCurrentRole": 7})       # keputusan peneliti 2026-11-28

    def test_prepare_reads_ladder_and_priority_from_the_graph(self):
        d = D.prepare_data(NODES, RELS)
        expected = DF.groupby([G.POSITION, "JobLevel"]).size()
        self.assertEqual(d.ladder, {p: {int(lv): int(n) for lv, n in g.droplevel(0).items()} for p, g in expected.groupby(level=0)})
        self.assertEqual(list(d.table.sort_values(e.ID)["priority"]), list(D.priority(DF.sort_values(e.ID).reset_index(drop=True))))
        self.assertTrue((d.table["stagnant"] == ((d.table["YearsSinceLastPromotion"] >= 3) | (d.table["YearsInCurrentRole"] >= 7))).all())
        self.assertNotIn(e.LABEL, d.table.columns)
        with self.assertRaisesRegex(ValueError, "does not carry"):
            D.prepare_data(*reference_graph(G.graph_table(DF.drop(columns=["training_gap", "career_velocity"]))))
        without_ladder = [r for r in RELS if r["type"] != "HAS_LEVEL"]
        with self.assertRaisesRegex(ValueError, "ladder"):
            D.prepare_data(NODES, without_ladder)
        renamed = [{**r, "type": "HOLDS_LEVEL"} if r["type"] == "HAS_LEVEL" else r for r in RELS]          # nama relasi pilihan agen KT
        self.assertEqual(D.prepare_data(NODES, renamed).ladder, d.ladder)
        flipped = [{**r, "a": r["b"], "b": r["a"]} if r["type"] == "HAS_LEVEL" else r for r in RELS]       # arah relasi terbalik
        self.assertEqual(D.prepare_data(NODES, flipped).ladder, d.ladder)


class TestTools(unittest.TestCase):
    def setUp(self):
        self.t = D.DevelopmentTools(D.prepare_data(NODES, RELS))
        self.table = self.t.d.table

    def high(self, position="Sales|Sales Executive"):
        return int(self.table[(self.table[G.POSITION] == position) & (self.table["priority"] == "high")][e.ID].iloc[0])

    def test_profile_and_position_evidence(self):
        p = self.t.data_profile()
        self.assertEqual(sum(p["priority_counts"].values()), len(DF))
        sales = next(x for x in p["positions"] if x["position"] == "Sales|Sales Executive")
        self.assertTrue(sales["external_context"])
        self.assertFalse(next(x for x in p["positions"] if x["position"] != "Sales|Sales Executive")["external_context"])
        b = self.t.position_evidence("Sales|Sales Executive")
        self.assertEqual((b["employees"], b["external_context"]["market_trend"], b["external_context"]["key_competencies"]),
                         (int((DF[G.POSITION] == "Sales|Sales Executive").sum()), "stable", "Sales and Marketing; Customer and Personal Service"))
        self.assertEqual(b["job_level_ladder"], self.t.d.ladder["Sales|Sales Executive"])
        self.assertEqual(self.t.position_evidence("Human Resources|Human Resources")["external_context"], "no external context for this position")
        self.assertIn("unknown position", self.t.position_evidence("Sales|Nope")["error"])

    def test_priority_list(self):
        pl = self.t.priority_list("Sales|Sales Executive")
        gaps = [x["training_gap"] for x in pl["employees"]]
        self.assertEqual(gaps, sorted(gaps, reverse=True))
        self.assertLessEqual(len(pl["employees"]), D.PRIORITY_LIST_LIMIT)
        self.assertIn("unknown position", self.t.priority_list("Sales|Nope")["error"])

    def test_recommendation_guardrails(self):
        pos = "Sales|Sales Executive"
        rec = lambda *a, **k: self.t.record_position_recommendation(pos, *a, **k)
        self.assertIn("call position_evidence", rec("s", [item(["training_gap"])], "l")["problems"][0])
        b = self.t.position_evidence(pos)
        median = b["medians"]["TrainingTimesLastYear"]
        bad = [([], "1 to 3"), ([item(["x"])] * 4, "1 to 3"), ([item([])], "no evidence_columns"), ([item(["Attrition"])], "not in this evidence"),
               ([item(["training_gap"], reason="Pelatihan pasti meningkatkan kinerja.")], "causal or certainty"),
               ([item(["training_gap"], reason="Karyawan akan dipromosikan setelah pelatihan.")], "no promotion can be promised"),
               ([item(["training_gap"], reason="Sesuai minat karyawan.")], "employee interests"),
               ([item(["training_gap"], reason="Median pelatihan 42 kali.")], "number 42 is not in the evidence"),
               ([item(["high"])], "column high is not in this evidence"), ([item(["medians.Nope"])], "column medians.Nope is not in this evidence"),
               ([item(["job_level_ladder.99"])], "must name keys of the evidence"),
               ([item(["training_gap"], action="Tinjau jadwal pelatihan. " * 6)], "action 1 has")]
        for recs, text in bad:
            with self.subTest(text):
                self.assertTrue(any(text in p for p in rec("Ringkasan.", recs, "Asosiasi.")["problems"]))
        hints = [p for p in rec("Ringkasan.", [item(["high"]), item(["Attrition"])], "Asosiasi.")["problems"] if "must name keys" in p]
        self.assertEqual(len(hints), 1)                                                  # petunjuk sekali per pengajuan
        self.assertTrue(any("must name keys" in p for p in rec("Ringkasan.", [item(["high"]), item(["training_gap"])], "Asosiasi.")["problems"]))
        self.assertFalse(any("must name keys" in p for p in rec("Ringkasan.", [item([])], "Asosiasi.")["problems"]))
        level = next(iter(b["job_level_ladder"]))
        nested = ["medians.TrainingTimesLastYear", "priority_counts.high", f"job_level_ladder.{level}", "medians", "share_stagnant", "external_context"]
        ok = rec(f"Median pelatihan posisi ini {median:g} kali.", [item(nested)], "Asosiasi, bukan sebab.")
        self.assertTrue(ok["accepted"], ok)
        ok = rec(f"Median pelatihan posisi ini {median:g} kali.", [item(["TrainingTimesLastYear", "key_competencies"])], "Asosiasi, bukan sebab.")
        self.assertTrue(ok["accepted"], ok)
        self.assertEqual(D.recommendations(self.t)[0]["level"], "position")
        self.assertEqual(len(self.t.rejected_recommendations), len(bad) + 4)

        # penafian di limits boleh (putaran 2026-12-01: 24 dari 29 penolakan); di ringkasan, aksi, dan alasan tetap ditolak
        disclaimer = "Asosiasi, bukan sebab; tidak ada jaminan promosi; tidak ada data minat karyawan."
        self.assertTrue(rec("Ringkasan.", [item(["training_gap"])], disclaimer)["accepted"])
        for summary, recs in [("Sesuai minat karyawan.", [item(["training_gap"])]),
                              ("Ringkasan.", [item(["training_gap"], action="Beri jaminan promosi")]),
                              ("Ringkasan.", [item(["training_gap"], reason="Karyawan akan dipromosikan.")])]:
            with self.subTest(summary=summary, recs=recs):
                self.assertTrue(any("no promotion can be promised" in p for p in rec(summary, recs, "Asosiasi.")["problems"]))

    def test_small_positions(self):
        tiny = DF.copy()
        few = tiny[tiny["Department"] == "Sales"][e.ID][:3]
        tiny.loc[tiny[e.ID].isin(few), "JobRole"] = "Manager"                                           # posisi Sales|Manager hanya 3 karyawan
        small = D.DevelopmentTools(D.prepare_data(*reference_graph(G.graph_table(tiny.drop(columns=G.GRAPH_ONLY)))))
        b = small.position_evidence("Sales|Manager")
        self.assertEqual((b["employees"], b["enough_data"]), (3, False))
        self.assertIn("below", small.record_position_recommendation("Sales|Manager", "s", [item(["training_gap"])], "l")["problems"][0])

    def test_hc2_gate_and_agent_loop(self):
        self.assertIn("GATE", self.t.request_hc2("minta")["error"])
        self.assertTrue(D.DevelopmentTools(D.prepare_data(NODES, RELS, hc2_approved=True)).request_hc2("x")["waiting_for_human"])
        pos, eid = "Sales|Sales Executive", self.high()
        median = self.t.position_evidence(pos)["medians"]["TrainingTimesLastYear"]
        script = [call("data_profile"), call("position_evidence", position=pos),
                  call("record_position_recommendation", position=pos, summary="Ringkas.", recommendations=[item(["training_gap"], reason="Median 999.")], limits="l"),
                  call("record_position_recommendation", position=pos, summary=f"Median pelatihan {median:g} kali.", recommendations=[item(["training_gap"])], limits="Asosiasi."),
                  call("employee_evidence", employee_id=eid),                         # alat loop individu: tidak ada di loop posisi
                  call("request_hc2", summary="Mohon tinjau."), call("finish", summary="Selesai.")]
        with tempfile.TemporaryDirectory() as tmp:
            t, meta = D.run_agent("d", D.prepare_data(NODES, RELS), FakeProvider(script), Path(tmp), pause=0)
        self.assertEqual((meta["status"], len(t.position_recommendations), len(t.rejected_recommendations)), ("finished", 1, 1))
        self.assertEqual([(r["level"], r["subject"]) for r in D.recommendations(t)], [("position", pos)])
        self.assertEqual(D.recommendations(t, {("position", "Sales|Manager")}), [])
        self.assertEqual(t.hc2_requests, ["Mohon tinjau."])
        names = [x.name for x in D.development_tools(t)]
        self.assertFalse({"employee_evidence", "record_individual_recommendation"} & set(names))


class TestMemory(unittest.TestCase):
    """Memori Level 3 fase Development (keputusan peneliti 2026-11-30): aturan lunak dari HC2 yang hanya memperketat."""

    def setUp(self):
        from agentic_ds.common.memory import Memory
        self.tmp = tempfile.TemporaryDirectory()
        self.memory = Memory(Path(self.tmp.name) / "m.jsonl")

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, kind, value, column=None):
        rule = {"kind": kind, "value": value, **({"column": column} if column else {})}
        return self.memory.write(agent="analytics", dataset="development", category=D.MEMORY_KINDS[kind][0], rule=rule, description="d",
                                 decision=D.MEMORY_KINDS[kind][1], reason="HC2", author="human", check=D.memory_check(self.memory))

    def test_record_observation_only_with_memory_and_never_applied(self):
        names = lambda t: [x.name for x in D.development_tools(t)]
        without = D.DevelopmentTools(D.prepare_data(NODES, RELS))
        self.assertNotIn("record_observation", names(without))
        t = D.DevelopmentTools(D.prepare_data(NODES, RELS), memory=self.memory)
        self.assertEqual(names(t)[-2:], ["record_observation", "finish"])
        tool = {x.name: x for x in D.development_tools(t)}["record_observation"]
        self.assertEqual(tool.func("posisi Sales|Manager kecil"), {"recorded": True, "id": "M-001"})
        self.assertEqual((t.observations, without.observations), (["M-001"], []))
        row = self.memory.entries()[-1]
        self.assertEqual((row["entry_type"], row["agent"], row["dataset"], row["status"], row["text"]),
                         ("observation", "analytics", "development", "unverified", "posisi Sales|Manager kecil"))
        self.assertEqual((self.memory.active(), self.memory.context_text("analytics", "development")), ([], ""))
        self.assertEqual(D.system_prompt(t), D.SYSTEM)                                               # observasi tidak masuk prompt

    def test_check_accepts_only_soft_rules_in_range(self):
        ok = [("stagnation_threshold", 1, "YearsSinceLastPromotion"), ("stagnation_threshold", 15, "YearsInCurrentRole"), ("position_minimum", 5, None),
              ("position_minimum", 30, None), ("program_excluded", "mentoring", None), ("forbidden_phrase", "akan segera naik level", None)]
        for kind, value, column in ok:
            self.assertTrue(self.write(kind, value, column)["accepted"], (kind, value))
        bad = [(("stagnation_threshold", 11, "YearsSinceLastPromotion"), "from 1 to 10"), (("stagnation_threshold", 1, "YearsInCurrentRole"), "from 2 to 15"),
               (("stagnation_threshold", 3, "YearsAtCompany"), "column must be one of"), (("stagnation_threshold", True, "YearsInCurrentRole"), "integer"),
               (("position_minimum", 4, None), "from 5 to 30"), (("position_minimum", 31, None), "from 5 to 30"), (("position_minimum", 6.5, None), "integer"),
               (("program_excluded", "bonus", None), "must be one of"), (("forbidden_phrase", "naik", None), "specific"),
               (("individual_limit", 30, None), "guardrails cannot be set")]
        for (kind, value, column), text in bad:
            with self.subTest(kind=kind, value=value):
                rule = {"kind": kind, "value": value, **({"column": column} if column else {})}
                entry = {"rule": rule, "category": D.MEMORY_KINDS.get(kind, ("x",))[0], "decision": D.MEMORY_KINDS.get(kind, ("", "accepted"))[1]}
                self.assertIn(text, D.memory_check()(entry))
        entry = {"rule": {"kind": "position_minimum", "value": 8}, "category": "development_program", "decision": "accepted"}
        self.assertIn("belongs to category", D.memory_check()(entry))
        self.assertIn("records a human decision", D.memory_check()({**entry, "category": "development_recommendation", "decision": "rejected"}))
        self.assertIn("may only hold", D.memory_check()({**entry, "category": "development_recommendation", "rule": {**entry["rule"], "x": 1}}))

    def test_stagnation_threshold_from_memory_changes_priority(self):
        self.write("stagnation_threshold", 2, "YearsSinceLastPromotion")
        self.write("stagnation_threshold", 4, "YearsSinceLastPromotion")                   # entri terbaru menang
        self.write("stagnation_threshold", 5, "YearsInCurrentRole")
        d = D.prepare_data(NODES, RELS, memory=self.memory)
        self.assertEqual((d.stagnation, d.stagnation_memory), ({"YearsSinceLastPromotion": 4, "YearsInCurrentRole": 5}, ["M-002", "M-003"]))
        self.assertEqual(list(d.table["priority"]), list(D.priority(d.table, {"YearsSinceLastPromotion": 4, "YearsInCurrentRole": 5})))
        self.assertNotEqual(list(d.table["priority"]), list(D.prepare_data(NODES, RELS).table["priority"]))
        t = D.DevelopmentTools(d, memory=self.memory)
        self.assertEqual([x["memory_entry"] for x in t.memory_log], ["M-002", "M-003"])
        self.assertEqual(D.prepare_data(NODES, RELS, stagnation={"YearsSinceLastPromotion": 9, "YearsInCurrentRole": 9}).stagnation["YearsInCurrentRole"], 9)

    def test_position_minimum_raises_the_floor(self):
        t0 = D.DevelopmentTools(D.prepare_data(NODES, RELS))
        size = t0.position_evidence("Sales|Sales Executive")["employees"]
        self.write("position_minimum", size + 1)
        t = D.DevelopmentTools(D.prepare_data(NODES, RELS), memory=self.memory)
        b = t.position_evidence("Sales|Sales Executive")
        self.assertEqual((b["enough_data"], b["minimum_employees"], b["memory"]), (False, size + 1, ["M-001"]))
        r = t.record_position_recommendation("Sales|Sales Executive", "s", [item(["training_gap"])], "l")
        self.assertIn(f"below {size + 1} employees (MEMORY M-001)", r["problems"][0])
        self.assertEqual(t.memory_log[0]["memory_entry"], "M-001")
        self.assertEqual(t.status()["memory_applied"], 1)

    def test_forbidden_phrase_and_prompt(self):
        self.write("forbidden_phrase", "rencanakan pelatihan terarah")
        t = D.DevelopmentTools(D.prepare_data(NODES, RELS), memory=self.memory)
        pos = "Sales|Sales Executive"
        t.position_evidence(pos)
        r = t.record_position_recommendation(pos, "Ringkas.", [item(["training_gap"])], "Asosiasi.")          # aksi bawaan memakai frasa itu
        self.assertTrue(any("MEMORY M-001" in p for p in r["problems"]), r)
        self.assertTrue(t.record_position_recommendation(pos, "Ringkas.", [item(["training_gap"], action="Tinjau jadwal pelatihan")], "Asosiasi.")["accepted"])
        self.assertIn("[M-001]", D.system_prompt(t))
        self.assertEqual(D.system_prompt(D.DevelopmentTools(D.prepare_data(NODES, RELS))), D.SYSTEM)
        client = FakeProvider([call("finish", summary="Selesai.")])
        run, _ = D.run_agent("d", D.prepare_data(NODES, RELS), client, Path(self.tmp.name), memory=self.memory, pause=0)
        self.assertIs(run.memory, self.memory)
        self.assertIn("[M-001]", client.systems[0])
        from agentic_ds.orchestrator import agents as ag
        clients = []

        def factory(name, d, limits):
            clients.append(FakeProvider([call("finish", summary="Selesai.")]))
            return clients[-1]
        summary = ag.development_analytics(ag.AgentSettings(client_factory=factory, pause=0), D.prepare_data(NODES, RELS, memory=self.memory),
                                           {"max_calls": 5, "max_tokens": 1000}, Path(self.tmp.name), "dev", self.memory)
        self.assertGreater(len(clients), 1)                                                     # loop posisi dan blok individu
        self.assertTrue(all("[M-001]" in c.systems[0] for c in clients))                       # penjalan orkestrator meneruskan memori ke tiap loop
        self.assertEqual(summary["memory_applied"], 0)


if __name__ == "__main__":
    unittest.main()
