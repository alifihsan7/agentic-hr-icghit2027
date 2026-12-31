"""Uji alat Knowledge Transformation Agent bersama: konfigurasi, pagar, memori, gerbang Neo4j, dan loop (klien palsu)."""
import json
import tempfile
import unittest
from pathlib import Path

from agentic_ds.common import kt_agent as kt
from agentic_ds.common.llm import Response
from tests.fake_llm import FakeProvider
from agentic_ds.common.memory import Memory
from tests.test_knowledge_graph import CFG, flat, yearly

FORBIDDEN = {"gender": "sensitive attribute"}


def setup_yearly(**kw):
    return kt.KTSetup(df=yearly(), id_column="employee_id", forbidden=FORBIDDEN, dataset="development", temporal=True, **kw)


def setup_flat(**kw):
    return kt.KTSetup(df=flat(), id_column="employee_id", forbidden=FORBIDDEN, dataset="retention", **kw)


def config_args(cfg=CFG):
    """Konfigurasi `knowledge_graph` dalam bentuk argumen alat yang diisi model."""
    args = {"entities": [{"column": c, **s} for c, s in cfg["entities"].items()],
            "between": [{"from_column": a, "to_column": b, "relation": r} for a, b, r in cfg.get("between", [])]}
    if "time" in cfg:
        args["time_column"] = cfg["time"]
    if "sequence" in cfg:
        args["sequence"] = dict(cfg["sequence"])
    if "year_nodes" in cfg:
        args["year_nodes"] = dict(cfg["year_nodes"])
    if "entity_properties" in cfg:
        args["entity_properties"] = [{"column": c, "properties": p} for c, p in cfg["entity_properties"].items()]
    return args


FLAT_ARGS = {"entities": [{"column": "department", "label": "Department"}, {"column": "region", "label": "Region"}],
             "between": [{"from_column": "region", "to_column": "department", "relation": "located_in"}]}


class TestSetup(unittest.TestCase):
    def test_allowed_columns(self):
        self.assertEqual(setup_flat().allowed_columns(), ["department", "education", "key_skill", "region", "previous_year_rating"])


class TestProfile(unittest.TestCase):
    def test_flat_and_yearly(self):
        p = kt.GraphTools(setup_flat()).schema_profile()
        self.assertEqual((p["rows"], p["employees"], p["format"]), (3, 3, "column|type|unique|empty|status"))
        self.assertEqual(p["columns"][0], "employee_id|numeric|unique=3|empty=0|id")
        self.assertIn("gender|text|unique=2|empty=0|FORBIDDEN: sensitive attribute", p["columns"])
        p = kt.GraphTools(setup_yearly()).schema_profile()
        self.assertEqual((p["rows"], p["employees"], p["format"]), (8, 3, "column|type|unique|empty|per_employee|status"))
        self.assertIn("job_title|text|unique=4|empty=0|changes_per_year|allowed", p["columns"])
        self.assertIn("department|text|unique=2|empty=0|constant|allowed", p["columns"])
        self.assertIn("previous_year_rating|numeric|unique=2|empty=2|constant|allowed", p["columns"])
        self.assertIn("per employee per year", p["note"])
        d = yearly()
        d.loc[3, "previous_year_rating"] = 2.0                          # karyawan 2: kosong lalu terisi
        p = kt.GraphTools(kt.KTSetup(df=d, id_column="employee_id", forbidden=FORBIDDEN, dataset="development", temporal=True)).schema_profile()
        self.assertIn("previous_year_rating|numeric|unique=3|empty=1|changes_per_year|allowed", p["columns"])


class TestProposeConfig(unittest.TestCase):
    def problems(self, tools=None, **args):
        result = (tools or kt.GraphTools(setup_yearly())).propose_config(**args)
        self.assertFalse(result["accepted"], result)
        return " | ".join(result["problems"])

    def test_reference_configuration_is_accepted(self):
        t = kt.GraphTools(setup_yearly())
        self.assertEqual(t.propose_config(**config_args()), {"accepted": True, "entities": 4, "between_relations": 2,
                                                              "employee_attributes": ["region", "previous_year_rating"]})
        self.assertEqual(t.cfg, {**CFG, "forbidden": ["gender"]})
        flat_tools = kt.GraphTools(setup_flat())
        self.assertTrue(flat_tools.propose_config(**FLAT_ARGS)["accepted"])
        self.assertEqual(set(flat_tools.cfg), {"id_column", "forbidden", "entities", "between"})
        self.assertEqual(flat_tools.cfg["entities"]["region"], {"label": "Region", "direct": True, "dynamic": False})

    def test_guardrail_rejections_are_recorded(self):
        t = kt.GraphTools(setup_yearly())
        text = self.problems(t, entities=[{"column": "gender", "label": "Gender"}])
        self.assertIn("GUARDRAIL: column 'gender' is forbidden (sensitive attribute); it cannot be an entity", text)
        self.problems(t, entities=[{"column": "department", "label": "Department"}], entity_properties=[{"column": "department", "properties": ["gender"]}])
        self.problems(t, **{**config_args(), "year_nodes": {"columns": ["gender"], "link": "job_title"}})
        self.assertEqual([r["role"] for r in t.rejections], ["an entity", "an entity property", "a year-node column"])

    def test_entity_problems(self):
        self.assertIn("not in the data", self.problems(entities=[{"column": "hobby", "label": "Hobby"}]))
        self.assertIn("is the employee id", self.problems(entities=[{"column": "employee_id", "label": "Person"}]))
        self.assertIn("label 'Job Title' is not valid", self.problems(entities=[{"column": "job_title", "label": "Job Title"}]))
        self.assertIn("label 'Employee' is not valid", self.problems(entities=[{"column": "region", "label": "Employee"}]))
        self.assertIn("label 'None' is not valid", self.problems(entities=[{"column": "region"}]))
        self.assertIn("different label", self.problems(entities=[{"column": "region", "label": "X"}, {"column": "department", "label": "X"}]))
        self.assertIn("at least one entity", self.problems(entities=[]))
        self.assertIn("at least one entity", self.problems())

    def test_between_problems(self):
        ents = [{"column": "department", "label": "Department"}, {"column": "region", "label": "Region"}]
        self.assertIn("both columns must be in the entity list",
                      self.problems(entities=ents, between=[{"from_column": "education", "to_column": "region", "relation": "r"}]))
        self.assertIn("both columns must be in the entity list",
                      self.problems(entities=ents, between=[{"from_column": "region", "to_column": "education", "relation": "r"}]))
        self.assertIn("relation name 'part of' is not valid",
                      self.problems(entities=ents, between=[{"from_column": "region", "to_column": "department", "relation": "part of"}]))

    def test_temporal_options_only_for_yearly_data(self):
        t = kt.GraphTools(setup_flat())
        for args in ({"entities": [{"column": "region", "label": "Region", "dynamic": True}]},
                     {"entities": [{"column": "region", "label": "Region", "direct": False}]},
                     {**FLAT_ARGS, "time_column": "previous_year_rating"}, {**FLAT_ARGS, "sequence": {"state": "region", "relation": "moved_to"}},
                     {**FLAT_ARGS, "year_nodes": {"columns": ["region"]}}):
            self.assertIn("only apply to data with one row per employee per year", self.problems(t, **args), args)

    def test_temporal_problems(self):
        args = config_args()
        self.assertIn("need time_column", self.problems(**{**args, "time_column": None}))
        self.assertIn("need time_column", self.problems(**{**args, "time_column": "job_title"}))
        self.assertIn("need time_column", self.problems(**{**args, "time_column": "hobby"}))
        self.assertIn("sequence needs state", self.problems(**{**args, "sequence": {"state": "region", "relation": "moved_to"}}))
        self.assertIn("sequence needs state", self.problems(**{**args, "sequence": {"state": "job_title", "relation": "moved to"}}))
        self.assertIn("at least one column", self.problems(**{**args, "year_nodes": {"columns": [], "link": "job_title"}}))
        self.assertIn("year_nodes.link must be", self.problems(**{**args, "year_nodes": {"columns": ["kpi_this_year"], "link": "region"}}))
        self.assertTrue(kt.GraphTools(setup_yearly()).propose_config(**{**args, "year_nodes": {"columns": ["kpi_this_year"]}})["accepted"])
        dynamic_only = {"entities": [{"column": "job_title", "label": "JobTitle", "dynamic": True}]}
        self.assertIn("need time_column", self.problems(**dynamic_only))
        self.assertTrue(kt.GraphTools(setup_yearly()).propose_config(**dynamic_only, time_column="year_index")["accepted"])

    def test_entity_properties(self):
        args = config_args()
        self.assertIn("'region' must be a column in the entity list",
                      self.problems(**{**args, "entity_properties": [{"column": "region", "properties": ["key_skill"]}]}))
        self.assertIn("'region' has more than one value for some 'department'",
                      self.problems(**{**args, "entity_properties": [{"column": "department", "properties": ["region"]}]}))
        self.assertIn("not in the data", self.problems(**{**args, "entity_properties": [{"column": "department", "properties": ["hobby"]}]}))

    def test_rejection_keeps_previous_graph(self):
        t = kt.GraphTools(setup_yearly())
        t.propose_config(**config_args())
        t.assemble_graph()
        t.evaluate_graph()
        t.propose_config(entities=[{"column": "gender", "label": "Gender"}])
        self.assertEqual(t.status()["passed"], True)
        t.propose_config(**config_args())
        self.assertEqual((t.nodes, t.evaluation), (None, None))                         # konfigurasi baru membuang graf lama


class TestGraphSteps(unittest.TestCase):
    def test_assemble_evaluate_and_status(self):
        t = kt.GraphTools(setup_yearly())
        self.assertIn("propose_config", t.assemble_graph()["error"])
        self.assertIn("assemble_graph", t.evaluate_graph()["error"])
        self.assertEqual(t.status(), {"configured": False, "assembled": False, "evaluated": False, "passed": None, "guardrail_rejections": 0})
        t.propose_config(**config_args())
        result = t.assemble_graph()
        self.assertEqual((result["nodes"], result["relations"], result["nodes_per_label"]["EmployeeYear"], result["relations_per_type"]["PROMOTED_TO"]),
                         (22, 37, 8, 2))
        self.assertTrue(next(iter(t.nodes)).startswith("development_agent|"))
        self.assertTrue(t.evaluate_graph()["passed"])
        self.assertEqual(t.status(), {"configured": True, "assembled": True, "evaluated": True, "passed": True, "guardrail_rejections": 0})
        t.assemble_graph()
        self.assertIsNone(t.evaluation)                                                 # rakit ulang membuang evaluasi lama

    def test_failing_graph(self):
        t = kt.GraphTools(setup_yearly())
        args = config_args()
        del args["year_nodes"]
        t.propose_config(**args)
        t.assemble_graph()
        self.assertFalse(t.evaluate_graph()["passed"])


    def test_required_columns(self):
        args = config_args({**CFG, "year_nodes": {"columns": ["kpi_this_year"], "link": "job_title"}})
        t = kt.GraphTools(setup_yearly(required_columns=("job_level", "kpi_this_year")))
        t.propose_config(**args)
        t.assemble_graph()
        result = t.evaluate_graph()
        self.assertEqual((result["passed"], result["missing_analytics_columns"]), (True, []))
        ambiguous = yearly()
        ambiguous.loc[(ambiguous.employee_id == 2) & (ambiguous.year_index == 1), "job_level"] = 2
        for required, passed in [(("job_level",), False), ((), True)]:
            t = kt.GraphTools(kt.KTSetup(df=ambiguous, id_column="employee_id", forbidden=FORBIDDEN, dataset="development",
                                         temporal=True, required_columns=required))
            t.propose_config(**args)
            t.assemble_graph()
            result = t.evaluate_graph()
            self.assertEqual(result["passed"], passed)
            self.assertEqual("missing_analytics_columns" in result, bool(required))
        self.assertEqual(result["coverage"], 1.0)                                       # pemeriksa netral tetap meluluskan
        t = kt.GraphTools(kt.KTSetup(df=ambiguous, id_column="employee_id", forbidden=FORBIDDEN, dataset="development",
                                     temporal=True, required_columns=("job_level",)))
        t.propose_config(**args)
        t.assemble_graph()
        result = t.evaluate_graph()
        self.assertEqual(result["missing_analytics_columns"], ["job_level"])
        self.assertIn("note", result)


class TestMemory(unittest.TestCase):
    def setUp(self):
        self.memory = Memory(Path(tempfile.mkdtemp()) / "m.jsonl")
        self.setup = setup_yearly()
        self.check = kt.memory_check(self.setup, self.memory)

    def write(self, category="kt_entity", rule=None, **kw):
        return self.memory.write(agent="kt", dataset="development", category=category, rule=rule or {"kind": "entity_rejected", "column": "education"},
                                 description="d", decision=kw.pop("decision", "rejected"), reason="r", author="human", check=self.check, **kw)

    def test_check(self):
        cases = {"unknown category": {"category": "kt_feature"}, "must be entity_rejected": {"rule": {"kind": "relation_rejected", "column": "education"}},
                 "decision 'rejected'": {"decision": "accepted"}, "allowed data column": {"rule": {"kind": "entity_rejected", "column": "gender"}},
                 "allowed data column ": {"rule": {"kind": "entity_rejected", "column": "employee_id"}},
                 "allowed data column  ": {"rule": {"kind": "entity_rejected", "column": "education", "x": 1}},
                 "two different allowed": {"category": "kt_relation", "rule": {"kind": "relation_rejected", "from_column": "region", "to_column": "region"}},
                 "two different allowed ": {"category": "kt_relation", "rule": {"kind": "relation_rejected", "from_column": "region", "to_column": "gender"}},
                 "two different allowed  ": {"category": "kt_relation", "rule": {"kind": "relation_rejected", "from_column": "region"}}}
        for expected, change in cases.items():
            result = self.write(**change)
            self.assertFalse(result["accepted"], expected)
            self.assertIn(expected.strip(), result["reason"])
        self.assertEqual(self.memory.entries(), [])
        self.assertTrue(self.write()["accepted"])
        self.assertTrue(self.write(category="kt_relation", rule={"kind": "relation_rejected", "from_column": "region", "to_column": "department"})["accepted"])

    def test_too_broad(self):
        allowed = self.setup.allowed_columns()                                          # 9 kolom: 4 boleh ditolak, kelima menyisakan 4
        for column in allowed[:4]:
            self.assertTrue(self.write(rule={"kind": "entity_rejected", "column": column})["accepted"], column)
        self.assertIn("too broad", self.write(rule={"kind": "entity_rejected", "column": allowed[4]})["reason"])
        self.memory.revoke("M-001", "x", "human")
        self.assertTrue(self.write(rule={"kind": "entity_rejected", "column": allowed[4]})["accepted"])

    def test_memory_tightens_configuration_and_is_logged(self):
        self.write()
        self.write(category="kt_relation", rule={"kind": "relation_rejected", "from_column": "job_title", "to_column": "job_level"})
        t = kt.GraphTools(self.setup, self.memory)
        result = t.propose_config(**config_args())
        self.assertFalse(result["accepted"])
        self.assertIn("MEMORY M-001: a human decided education is not an entity", result["problems"][0])
        self.assertIn("MEMORY M-002: a human rejected the relation job_title -> job_level", result["problems"][1])
        self.assertEqual(t.memory_log, [{"memory_entry": "M-001", "effect": "rejected entity education"},
                                        {"memory_entry": "M-002", "effect": "rejected relation job_title->job_level"}])
        self.assertEqual(t.status()["memory_applied"], 2)
        args = config_args()
        args["entities"] = [e for e in args["entities"] if e["column"] != "education"]
        args["between"] = [b for b in args["between"] if b["to_column"] != "job_level"]
        self.assertTrue(t.propose_config(**args)["accepted"])
        other = Memory(Path(tempfile.mkdtemp()) / "m.jsonl")
        other.write(agent="kt", dataset="retention", category="kt_entity", rule={"kind": "entity_rejected", "column": "education"},
                    description="d", decision="rejected", reason="r", author="human", check=lambda e: None)
        self.assertTrue(kt.GraphTools(self.setup, other).propose_config(**config_args())["accepted"])

    def test_observation(self):
        t = kt.GraphTools(self.setup, self.memory)
        self.assertEqual(t.record_observation("level terlalu sedikit"), {"recorded": True, "id": "M-001"})
        self.assertEqual(self.memory.active(), [])
        self.assertEqual(t.observations, ["M-001"])


def calls(*pairs):
    return Response(tool_calls=[{"name": name, "args": args} for name, args in pairs])


class TestToolsAndLoop(unittest.TestCase):
    def test_tool_list(self):
        names = lambda t: [x.name for x in kt.graph_tools(t)]
        base = ["schema_profile", "propose_config", "assemble_graph", "evaluate_graph", "status", "finish"]          # tanpa load_neo4j (2026-12-02)
        self.assertEqual(names(kt.GraphTools(setup_flat())), base)
        memory = Memory(Path(tempfile.mkdtemp()) / "m.jsonl")
        self.assertEqual(names(kt.GraphTools(setup_flat(), memory)), base[:-1] + ["record_observation", "finish"])
        flat_schema = kt.graph_tools(kt.GraphTools(setup_flat()))[1].parameters["properties"]
        yearly_schema = kt.graph_tools(kt.GraphTools(setup_yearly()))[1].parameters["properties"]
        self.assertEqual(set(flat_schema), {"entities", "between", "entity_properties"})
        self.assertEqual(set(yearly_schema), {"entities", "between", "entity_properties", "time_column", "sequence", "year_nodes"})
        self.assertEqual(set(flat_schema["entities"]["items"]["properties"]), {"column", "label"})
        self.assertEqual(set(yearly_schema["entities"]["items"]["properties"]), {"column", "label", "direct", "dynamic"})
        self.assertNotIn("changing per year", kt.graph_tools(kt.GraphTools(setup_flat()))[0].description)
        evaluate = lambda setup: kt.graph_tools(kt.GraphTools(setup))[3].description
        self.assertNotIn("Analytics", evaluate(setup_yearly()))
        self.assertIn("Analytics stage reads", evaluate(setup_yearly(required_columns=("job_level",))))

    def test_system_prompt(self):
        memory = Memory(Path(tempfile.mkdtemp()) / "m.jsonl")
        t = kt.GraphTools(setup_yearly(), memory)
        self.assertEqual(kt.system_prompt("INTRO", t), "INTRO\n" + kt.RULES)
        memory.write(agent="kt", dataset="development", category="kt_entity", rule={"kind": "entity_rejected", "column": "education"},
                     description="d", decision="rejected", reason="r", author="human", check=kt.memory_check(t.s, memory))
        text = kt.system_prompt("INTRO", t)
        self.assertTrue(text.startswith("INTRO\n" + kt.RULES + kt.MEMORY_HEADER))
        self.assertIn("[M-001]", text)
        self.assertIn("in Indonesian", kt.RULES)

    def test_run_agent(self):
        out = Path(tempfile.mkdtemp())
        script = [calls(("schema_profile", {})),
                  calls(("propose_config", {"entities": [{"column": "gender", "label": "Gender"}]})),
                  calls(("propose_config", config_args()), ("assemble_graph", {}), ("evaluate_graph", {})),
                  calls(("load_neo4j", {"reason": "selesai"})),                                 # alat lama: tidak ada lagi
                  calls(("finish", {"summary": "Graf lulus; gender ditolak pagar."}))]
        client = FakeProvider(script)
        t, meta = kt.run_agent("t", setup_yearly(), "INTRO", "GOAL", client, out, pause=0)
        self.assertEqual((meta["status"], meta["steps"]), ("finished", 5))
        self.assertTrue(t.evaluation["passed"])
        self.assertEqual(len(t.rejections), 1)
        self.assertEqual(t.summary, "Graf lulus; gender ditolak pagar.")
        trace = [json.loads(line) for line in (out / "trace_agent_t.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual([r["tool"] for r in trace], ["schema_profile", "propose_config", "propose_config", "assemble_graph", "evaluate_graph", "load_neo4j", "finish"])
        self.assertIn("unknown tool: load_neo4j", trace[5]["result"])                           # penyimpanan ke Neo4j bukan tugas agen
        self.assertEqual(client.systems[0], "INTRO\n" + kt.RULES)
        self.assertNotIn("load_neo4j", kt.RULES)
        self.assertIn("GOAL", client.prompts[0])
        self.assertIn("GUARDRAIL", client.prompts[2])


if __name__ == "__main__":
    unittest.main()
