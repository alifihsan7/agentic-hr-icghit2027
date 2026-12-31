"""Uji tanya agen di gerbang HC2 (orchestrator/questions.py) dengan klien model palsu dan data Retention sintetis."""
import json
import tempfile
import unittest
import warnings
from pathlib import Path

from tests import fake_neo4j
from agentic_ds.common.llm import Response
from tests.fake_llm import FakeProvider
from agentic_ds.orchestrator import agents as ag
from agentic_ds.orchestrator import questions as qs
from agentic_ds.stages.stage5_knowledge_transformation import graph as R5
from tests.test_stage6_retention import DF, biggest_cell, trained


def setUpModule():
    warnings.simplefilter("ignore")


def calls(*pairs):
    return Response(tool_calls=[{"name": name, "args": args} for name, args in pairs], input_tokens=100, output_tokens=20)


def phases(retention: dict) -> dict:
    """`agent_results` dengan satu fase Retention, seperti yang ditulis tahap 6."""
    return {"analytics": {"agent": "analytics", "status": retention["status"], "phases": {"retention": retention}}}


def retention_of(results: dict) -> dict:
    return results["analytics"]["phases"]["retention"]


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self.tmp.name)
        self.t = trained()
        self.cell = biggest_cell(self.t)
        self.state = {"output_dir": str(self.root), "round": 1, "limits": {"analytics": {"max_calls": 10, "max_tokens": 50_000}},
                      "agent_results": phases({"status": "finished", "calls": 4, "tokens": 20_000, "summary": "Ringkasan.",
                                               "recommendations": [{"phase": self.cell[0], "cluster": self.cell[1], "n": 7}]})}

    def tearDown(self):
        self.tmp.cleanup()

    def settings(self, script):
        self.provider = FakeProvider(script)
        return ag.AgentSettings(client_factory=lambda name, d, limits: self.provider, pause=0, sleep=lambda s: None)

    def ask(self, script, question="Kenapa sel ini berisiko?"):
        return qs.ask(self.state, "retention", question, self.settings(script), tools=self.t)


class TestAsk(Base):
    def test_answer_from_evidence_is_recorded(self):
        phase, cluster = self.cell
        b = self.t.cell_evidence(phase, cluster)
        r = self.ask([calls(("cell_evidence", {"phase": phase, "cluster": cluster})),
                      calls(("answer", {"text": f"Sel ini berisi {b['n']} karyawan, {b['exited']} keluar ({round(b['exit_rate'] * 100, 1)}%)."}))])
        self.assertEqual((r["id"], r["status"], r["analysis"], r["point"], r["answer_attempts"]), ("Q-001", "answered", "retention", "HC2", 1))
        self.assertIn(str(b["n"]), r["answer"])
        self.assertEqual(qs.asked(self.state), [r])
        self.assertEqual(r["limits"], {"max_calls": 6, "max_tokens": 30_000})                    # sisa batas Analytics
        self.assertEqual(qs.remaining_limits(self.state, "retention"), {"max_calls": 6 - r["calls"], "max_tokens": 30_000 - r["tokens"]})
        self.assertEqual(self.ask([calls(("answer", {"text": "Bukti tidak cukup untuk menjawab."}))])["id"], "Q-002")

    def test_remaining_limits_use_the_main_loop_only(self):
        r = retention_of(self.state["agent_results"])
        r.update(calls=4, tokens=60_000, loop_calls=3, loop_tokens=20_000)                       # total fase memuat loop program
        self.assertEqual(qs.remaining_limits(self.state, "retention"), {"max_calls": 7, "max_tokens": 30_000})
        self.assertTrue(qs.budget_left(self.state, "retention"))
        del r["loop_tokens"], r["loop_calls"]                                                     # hasil lama: total fase
        self.assertEqual(qs.remaining_limits(self.state, "retention"), {"max_calls": 6, "max_tokens": -10_000})

    def test_unsupported_answer_is_rejected(self):
        bad = calls(("answer", {"text": "Ada 999 karyawan dan lembur menyebabkan keluar."}))
        r = self.ask([bad, bad, bad])
        self.assertEqual((r["status"], r["answer"], r["answer_attempts"]), ("rejected", None, 3))
        self.assertTrue(any("999" in p for p in r["problems"]) and any("causal" in p for p in r["problems"]))

    def test_numbers_from_the_question_and_report_are_allowed(self):
        r = self.ask([calls(("agent_report", {})), calls(("answer", {"text": "Rekomendasi sel ini mencakup 7 karyawan, sesuai angka 42 di pertanyaan."}))],
                     question="Apakah 42 relevan?")
        self.assertEqual(r["status"], "answered")

    def test_role_department_check(self):
        r = self.ask([calls(("answer", {"text": "Sales Executive di Research & Development."}))] * 3)
        self.assertTrue(any("no employee has job role Sales Executive" in p for p in r["problems"]))

    def test_only_read_tools(self):
        names = {t.name for t in qs.QuestionSession(self.state, "retention", "x", self.t).tool_list()}
        self.assertEqual(names, {"data_profile", "get_cluster", "cell_evidence", "graph_cell_evidence", "status", "agent_report", "answer"})
        before = (dict(self.t.recommendations), self.t.clusters.copy())
        self.ask([calls(("record_recommendation", {"phase": "x", "cluster": "A", "summary": "s", "recommendations": [], "limits": "l"})),
                  calls(("answer", {"text": "Tidak ada."}))])
        self.assertEqual(self.t.recommendations, before[0])
        self.assertTrue(self.t.clusters.equals(before[1]))

    def test_problems_before_asking(self):
        p = lambda **kw: qs.problem({**self.state, **kw.pop("state", {})}, kw.get("analysis", "retention"), kw.get("question", "Kenapa?"))
        self.assertIsNone(p())
        self.assertIn("analisis harus", p(analysis="x"))
        self.assertIn("tidak berjalan", p(analysis="development"))           # fase Development tidak berjalan pada alur ini
        self.assertIn("kosong", p(question=" "))
        self.assertIn("lebih dari", p(question="a" * (qs.QUESTION_LIMIT + 1)))
        self.assertIn("tidak berjalan", p(state={"agent_results": phases({"status": ag.FAILED})}))
        self.assertIn("tidak berjalan", p(state={"agent_results": {}}))
        self.assertIn("habis", p(state={"limits": {"analytics": {"max_calls": 5, "max_tokens": 50_000}}}))      # sisa 1 panggilan
        self.assertIn("habis", p(state={"limits": {"analytics": {"max_calls": 10, "max_tokens": 24_999}}}))     # sisa 4.999 token
        self.assertIsNone(p(state={"limits": {"analytics": {"max_calls": 6, "max_tokens": 25_000}}}))           # tepat di batas: boleh
        with self.assertRaisesRegex(ValueError, "kosong"):
            qs.ask(self.state, "retention", "", self.settings([]), tools=self.t)


class TestRestore(Base):
    def test_scores_and_clusters_restored_from_stage6_file(self):
        data_file, config_file, risk_file = self.root / "retention.csv", self.root / "graph.json", self.root / "risk.csv"
        DF.to_csv(data_file, index=False)
        config_file.write_text(json.dumps({"config": R5.REFERENCE_CONFIG, "namespace": "x"}), encoding="utf-8")
        ag.employee_risk_table(self.t).to_csv(risk_file, index=False)
        state = {**self.state, "files": {"data": str(data_file)}, "graph": {"config_file": str(config_file)}}
        fake_neo4j.store_graph_of(state)                                                     # sesi HC2 membaca graf dari Neo4j
        retention_of(state["agent_results"]).update(risk_file=str(risk_file), cluster_settings=self.t.cluster_settings,
                                                             cluster_features=self.t.cluster_features)
        restored = qs.retention_tools(state)
        self.assertEqual(list(restored.clusters), list(self.t.clusters))
        self.assertEqual(restored.cell_evidence(*self.cell), self.t.cell_evidence(*self.cell))
        self.assertEqual(restored.get_cluster("B")["n"], self.t.get_cluster("B")["n"])
        retention_of(state["agent_results"])["hr_request"] = {"cluster": "B"}           # pagar tahap 6 ikut dipulihkan
        state["memory_path"] = str(self.root / "memory.jsonl")
        restored = qs.retention_tools(state)
        self.assertEqual((restored.request, restored.memory is not None), ({"cluster": "B"}, True))
        self.assertIn("outside the request", restored.record_recommendation(self.cell[0], "A", "s", [], "l")["problems"][0])
        self.assertIsNone(qs.retention_tools({**state, "memory_path": None}).memory)


def good_items(b, reason=None):
    c0, c1 = b["standing_out"][0][0], b["standing_out"][1][0]
    return [{"action": "Tinjau beban kerja tim", "evidence_columns": [c0], "reason": reason or f"Nilai {c0} di sel ini {b['standing_out'][0][2]}."},
            {"action": "Perkuat dialog atasan", "evidence_columns": [c1], "reason": f"{c1} menonjol di sel ini."}]


class TestRevision(Base):
    def revise(self, script, request="Perbaiki rekomendasi sel ini."):
        return qs.ask(self.state, "retention", request, self.settings(script), tools=self.t, kind="revision")

    def record_call(self, items, summary=None):
        phase, cluster = self.cell
        b = self.t.cell_evidence(phase, cluster)
        return calls(("record_recommendation", {"phase": phase, "cluster": cluster, "summary": summary or f"Sel berisi {b['n']} karyawan.",
                                                "recommendations": items, "limits": "Asosiasi; bukan sebab."}))

    def test_revision_passes_the_stage6_checker_and_is_a_proposal(self):
        phase, cluster = self.cell
        b = self.t.cell_evidence(phase, cluster)
        before = json.dumps(self.state["agent_results"])
        r = self.revise([calls(("agent_report", {})), calls(("cell_evidence", {"phase": phase, "cluster": cluster})),
                         self.record_call(good_items(b, reason="Lembur menyebabkan keluar.")),           # klaim sebab: ditolak pemeriksa tahap 6
                         self.record_call(good_items(b)), calls(("finish_revision", {"summary": "Klaim sebab dibuang."}))])
        self.assertEqual((r["kind"], r["status"], r["rejected_recommendations"], r["answer"]), ("revision", "revised", 1, "Klaim sebab dibuang."))
        self.assertEqual([(c["phase"], c["cluster"], c["n"]) for c in r["recommendations"]], [(phase, cluster, b["n"])])
        self.assertEqual(r["recommendations"][0]["recommendations"][0]["action"], "Tinjau beban kerja tim")
        self.assertEqual(json.dumps(self.state["agent_results"]), before)                                    # tahap 6 tidak berubah
        self.assertEqual(list(qs.revisions(self.state)), [r["id"]])

    def test_revision_must_keep_the_unit_items(self):
        phase, cluster = self.cell
        b = self.t.cell_evidence(phase, cluster)
        retention_of(self.state["agent_results"])["recommendations"][0]["recommendations"] = [{"action": "a"}, {"action": "b"}, {"action": "c"}]
        c2 = b["standing_out"][2][0]
        three = good_items(b) + [{"action": "Pantau kolom ketiga", "evidence_columns": [c2], "reason": f"{c2} menonjol di sel ini."}]
        r = self.revise([self.record_call(good_items(b)),                                   # 2 dari 3 butir: unit diganti seluruhnya, ditolak
                         self.record_call(three), calls(("finish_revision", {"summary": "Satu butir diperbaiki, dua tetap."}))])
        self.assertEqual((r["status"], r["rejected_recommendations"]), ("revised", 1))
        self.assertIn("this unit has 3 recommendations", self.provider.prompts[1])
        self.assertEqual(len(r["recommendations"][0]["recommendations"]), 3)

    def test_only_cells_recorded_in_this_session(self):
        self.t.recommendations[("phase_x", "A")] = {"summary": "lama", "recommendations": []}
        phase, cluster = self.cell
        r = self.revise([calls(("cell_evidence", {"phase": phase, "cluster": cluster})), self.record_call(good_items(self.t.cell_evidence(phase, cluster))),
                         calls(("finish_revision", {"summary": "s"}))])
        self.assertEqual([(c["phase"], c["cluster"]) for c in r["recommendations"]], [self.cell])

    def test_nothing_recorded_is_not_selectable(self):
        r = self.revise([calls(("finish_revision", {"summary": "Permintaan tidak dapat dipenuhi dengan bukti."}))])
        self.assertEqual((r["status"], r["recommendations"]), ("no_revision", []))
        self.assertEqual(qs.revisions(self.state), {})
        self.assertIsNotNone(qs.revision_problem(self.state, [r["id"]]))

    def test_revision_tools(self):
        names = {t.name for t in qs.RevisionSession(self.state, "retention", "x", self.t).tool_list()}
        self.assertEqual(names, {"data_profile", "get_cluster", "cell_evidence", "graph_cell_evidence", "status", "record_recommendation",
                                 "agent_report", "finish_revision"})
        self.assertIn("jenis harus", qs.problem(self.state, "retention", "x", kind="edit"))

    def test_revision_has_more_steps_than_a_question(self):
        r = self.revise([calls(("status", {}))] * qs.MAX_STEPS + [calls(("finish_revision", {"summary": "selesai"}))])
        self.assertEqual(r["answer"], "selesai")

class TestApply(Base):
    def write(self, qid, analysis, recs, status="revised"):
        f = qs.questions_path(self.state)
        f.parent.mkdir(parents=True, exist_ok=True)
        with open(f, "a", encoding="utf-8") as h:
            h.write(json.dumps({"id": qid, "kind": "revision", "analysis": analysis, "status": status, "recommendations": recs}) + "\n")

    def test_replace_same_cell_and_add_new(self):
        phase, cluster = self.cell
        retention_of(self.state["agent_results"])["recommendations"] = [{"phase": phase, "cluster": cluster, "summary": "asli"},
                                                                                 {"phase": "p2", "cluster": "B", "summary": "tetap"}]
        self.write("Q-001", "retention", [{"phase": phase, "cluster": cluster, "summary": "revisi"}, {"phase": "p3", "cluster": "C", "summary": "baru"}])
        r = retention_of(qs.apply_revisions(self.state, ["Q-001"]))
        self.assertEqual([(x["phase"], x["summary"], x.get("revision")) for x in r["recommendations"]],
                         [(phase, "revisi", "Q-001"), ("p2", "tetap", None), ("p3", "baru", "Q-001")])
        self.assertEqual([x["summary"] for x in r["stage6_recommendations"]], ["asli", "tetap"])
        self.assertEqual(r["revision"], "Q-001")
        self.write("Q-002", "retention", [{"phase": "p2", "cluster": "B", "summary": "revisi 2"}])
        again = retention_of(qs.apply_revisions({**self.state, "agent_results": phases(r)}, ["Q-002"]))
        self.assertEqual([x["summary"] for x in again["recommendations"]], ["revisi", "revisi 2", "baru"])        # revisi sebelumnya tetap
        self.assertEqual([x["summary"] for x in again["stage6_recommendations"]], ["asli", "tetap"])             # asli tahap 6 tidak ditimpa

    def test_revision_problem_and_gate(self):
        from agentic_ds.orchestrator.gates import hc_check
        self.write("Q-001", "retention", [{"phase": "p", "cluster": "A"}])
        self.write("Q-002", "retention", [{"phase": "p", "cluster": "B"}])
        self.write("Q-003", "retention", [], status="no_revision")
        p = lambda ids: qs.revision_problem(self.state, ids)
        self.assertIsNone(p(["Q-001"]))
        self.assertIn("list", p("Q-001"))
        self.assertIn("unknown", p(["Q-003"]))
        self.assertIn("one revision per analysis", p(["Q-001", "Q-002"]))
        check = hc_check("HC2", revision_check=p)
        self.assertIsNone(check({"decision": "revise", "reason": "pakai revisi", "revisions": ["Q-001"]}))
        self.assertIsNone(check({"decision": "approve", "reason": "", "revisions": []}))
        self.assertIn("decision revise", check({"decision": "approve", "reason": "", "revisions": ["Q-001"]}))
        self.assertIn("unknown", check({"decision": "revise", "reason": "r", "revisions": ["Q-009"]}))
        self.assertIn("only be chosen at HC2", hc_check("HC1", revision_check=p)({"decision": "revise", "reason": "r", "revisions": ["Q-001"]}))
        self.assertIn("only be chosen at HC2", hc_check("HC2")({"decision": "revise", "reason": "r", "revisions": ["Q-001"]}))


if __name__ == "__main__":
    unittest.main()
