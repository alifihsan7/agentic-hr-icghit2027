"""Uji perakit graf, pembaca graf, pemeriksa netral, dan pemuatan Neo4j (data sintetis, driver palsu)."""
import copy
import sys
import types
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from agentic_ds.common import knowledge_graph as kg
from agentic_ds.common import neo4j_store
import tests
from tests import fake_neo4j

ROWS = [  # employee_id, department, education, year_index, job_title, job_level, kpi, key_skill, region, rating, gender
    (1, "Legal", "Bachelor", 0, "Associate", 1, "3", "contracts", "r1", 3.0, "m"),
    (1, "Legal", "Bachelor", 1, "Associate", 1, "3.5", "contracts", "r1", 3.0, "m"),
    (1, "Legal", "Bachelor", 2, "Officer", 2, "4", "contracts", "r1", 3.0, "m"),
    (2, "Legal", "Master", 0, "Associate", 1, "3", "contracts", "r2", np.nan, "f"),
    (2, "Legal", "Master", 1, "Associate", 1, "not_evaluated", "contracts", "r2", np.nan, "f"),
    (3, "HR", "Unknown", 0, "HR Assistant", 1, "2", "people", "r1", 4.0, "m"),
    (3, "HR", "Unknown", 1, "HR Officer", 2, "3", "people", "r1", 4.0, "m"),
    (3, "HR", "Unknown", 2, "HR Officer", 2, "3", "people", "r1", 4.0, "m"),
]
COLUMNS = ["employee_id", "department", "education", "year_index", "job_title", "job_level", "kpi_this_year", "key_skill", "region",
           "previous_year_rating", "gender"]
CFG = {"id_column": "employee_id", "forbidden": ["gender"], "time": "year_index",
       "entities": {"department": {"label": "Department", "direct": True, "dynamic": False},
                    "education": {"label": "Education", "direct": True, "dynamic": False},
                    "job_title": {"label": "JobTitle", "direct": True, "dynamic": True},
                    "job_level": {"label": "Level", "direct": False, "dynamic": True}},
       "between": [("job_title", "department", "part_of"), ("job_title", "job_level", "has_level")],
       "sequence": {"state": "job_title", "relation": "promoted_to"},
       "year_nodes": {"columns": ["job_level", "kpi_this_year"], "link": "job_title"},
       "entity_properties": {"department": ["key_skill"]}}
FLAT_CFG = {"id_column": "employee_id", "forbidden": ["gender"],
            "entities": {"department": {"label": "Department", "direct": True, "dynamic": False}, "region": {"label": "Region", "direct": True, "dynamic": False}},
            "between": [("region", "department", "located_in")]}


def yearly():
    return pd.DataFrame(ROWS, columns=COLUMNS)


def flat():
    """Satu baris per karyawan (seperti Retention)."""
    return yearly().drop_duplicates("employee_id").drop(columns=["year_index", "job_title", "job_level", "kpi_this_year"]).reset_index(drop=True)


def counts(items, key):
    return dict(sorted(pd.Series([key(x) for x in items]).value_counts().items()))


def rel(rels, a, b, kind):
    return [r for r in rels if r["a"].endswith(a) and r["b"].endswith(b) and r["type"] == kind]


class TestHelpers(unittest.TestCase):
    def test_clean_and_value_key(self):
        self.assertEqual([type(kg.clean(x)) for x in (np.int64(1), np.float64(1.5), np.bool_(True), "a", pd.Timestamp("2020-01-01"))],
                         [int, float, bool, str, str])
        self.assertEqual(kg.value_key("3"), kg.value_key(3.0))
        self.assertEqual(kg.value_key(" a "), ("s", "a"))
        self.assertNotEqual(kg.value_key(True), kg.value_key(1))
        self.assertEqual(kg.value_key(np.bool_(False)), ("b", False))
        self.assertEqual(kg.value_key(None), ("s", "None"))

    def test_relation_names(self):
        self.assertEqual(kg.relation_type("part of-x"), "PART_OF_X")
        self.assertEqual((kg.entity_relation("JobTitle"), kg.link_relation("JobTitle")), ("HAS_JOBTITLE", "IN_JOBTITLE"))

    def test_static_columns(self):
        self.assertEqual(kg.static_columns(yearly(), CFG), ["region", "previous_year_rating"])
        self.assertEqual(kg.static_columns(flat(), FLAT_CFG), ["education", "key_skill", "previous_year_rating"])
        no_years = {k: v for k, v in CFG.items() if k != "year_nodes"}                 # kpi berubah per tahun: bukan atribut karyawan
        self.assertNotIn("kpi_this_year", kg.static_columns(yearly(), no_years))
        self.assertEqual(kg.static_columns(flat()[["employee_id", "department"]], FLAT_CFG), [])
        d = yearly()
        d.loc[3, "previous_year_rating"] = 2.0                         # karyawan 2: kosong lalu terisi, jadi tidak konstan
        self.assertEqual(kg.static_columns(d, CFG), ["region"])


class TestAssemble(unittest.TestCase):
    def setUp(self):
        self.nodes, self.rels = kg.assemble(yearly(), CFG, "t")

    def test_counts(self):
        self.assertEqual(counts(self.nodes.values(), lambda v: v["label"]),
                         {"Department": 2, "Education": 3, "Employee": 3, "EmployeeYear": 8, "JobTitle": 4, "Level": 2})
        self.assertEqual(counts(self.rels, lambda r: r["type"]),
                         {"HAS_DEPARTMENT": 3, "HAS_EDUCATION": 3, "HAS_JOBTITLE": 5, "HAS_LEVEL": 4, "HAS_YEAR": 8, "IN_JOBTITLE": 8,
                          "PART_OF": 4, "PROMOTED_TO": 2})

    def test_nodes(self):
        self.assertEqual(self.nodes["t|Employee|2"], {"label": "Employee", "props": {"uid": "t|Employee|2", "dataset": "t", "employee_id": 2, "region": "r2"}})
        self.assertEqual(self.nodes["t|Department|Legal"]["props"],
                         {"uid": "t|Department|Legal", "dataset": "t", "value": "Legal", "source_column": "department", "key_skill": "contracts"})
        self.assertEqual(self.nodes["t|EmployeeYear|1|2"]["props"],
                         {"uid": "t|EmployeeYear|1|2", "dataset": "t", "employee_id": 1, "year": 2, "year_index": 2, "job_level": 2, "kpi_this_year": "4"})
        self.assertIsInstance(self.nodes["t|Level|2"]["props"]["value"], int)
        self.assertFalse(any("gender" in v["props"] for v in self.nodes.values()))

    def test_relations(self):
        self.assertEqual(rel(self.rels, "Employee|1", "JobTitle|Associate", "HAS_JOBTITLE")[0]["props"], {"start_year": 0, "end_year": 1})
        self.assertEqual(rel(self.rels, "Employee|1", "JobTitle|Officer", "HAS_JOBTITLE")[0]["props"], {"start_year": 2, "end_year": 2})
        self.assertEqual(rel(self.rels, "JobTitle|Associate", "Department|Legal", "PART_OF")[0]["props"], {"weight": 2})
        self.assertEqual([r["props"]["weight"] for r in rel(self.rels, "Associate", "Officer", "PROMOTED_TO")], [1])
        self.assertEqual(len(rel(self.rels, "EmployeeYear|3|1", "JobTitle|HR Officer", "IN_JOBTITLE")), 1)
        self.assertEqual(rel(self.rels, "Employee|1", "EmployeeYear|1|0", "HAS_YEAR")[0]["la"], "Employee")
        self.assertFalse(any(r["b"].startswith("t|Level") and r["a"].startswith("t|Employee") for r in self.rels))   # level tidak langsung

    def test_sequence_ignores_repeats_and_counts_returns(self):
        d = yearly()
        d.loc[d["employee_id"] == 3, "job_title"] = ["HR Assistant", "HR Officer", "HR Assistant"]
        d.loc[d["employee_id"] == 3, "job_level"] = [1, 2, 1]
        _, rels = kg.assemble(d, CFG, "t")
        self.assertEqual(sorted((r["a"].split("|")[-1], r["b"].split("|")[-1]) for r in rels if r["type"] == "PROMOTED_TO"),
                         [("Associate", "Officer"), ("HR Assistant", "HR Officer"), ("HR Officer", "HR Assistant")])
        self.assertEqual(rel(rels, "Employee|3", "JobTitle|HR Assistant", "HAS_JOBTITLE")[0]["props"], {"start_year": 0, "end_year": 2})

    def test_rows_are_sorted_by_time_before_paths(self):
        shuffled = yearly().iloc[::-1].reset_index(drop=True)
        nodes, rels = kg.assemble(shuffled, CFG, "t")
        self.assertEqual(counts(rels, lambda r: r["type"]), counts(self.rels, lambda r: r["type"]))
        self.assertEqual([r for r in rels if r["type"] == "PROMOTED_TO"][0]["a"], "t|JobTitle|Associate")

    def test_empty_values_are_skipped(self):
        d = yearly()
        d.loc[0, "kpi_this_year"] = np.nan
        d.loc[3, "job_title"] = np.nan
        nodes, rels = kg.assemble(d, CFG, "t")
        self.assertNotIn("kpi_this_year", nodes["t|EmployeeYear|1|0"]["props"])
        self.assertEqual(len([r for r in rels if r["a"] == "t|EmployeeYear|2|0"]), 0)
        self.assertNotIn("previous_year_rating", nodes["t|Employee|2"]["props"])

    def test_entity_property_must_be_constant(self):
        d = yearly()
        d.loc[0, "key_skill"] = "other"
        with self.assertRaisesRegex(ValueError, "key_skill is not constant for department = Legal"):
            kg.assemble(d, CFG, "t")

    def test_flat_data(self):
        nodes, rels = kg.assemble(flat(), FLAT_CFG, "f")
        self.assertEqual(counts(nodes.values(), lambda v: v["label"]), {"Department": 2, "Employee": 3, "Region": 2})
        self.assertEqual(counts(rels, lambda r: r["type"]), {"HAS_DEPARTMENT": 3, "HAS_REGION": 3, "LOCATED_IN": 3})
        self.assertEqual(nodes["f|Employee|3"]["props"]["education"], "Unknown")
        empty = flat()
        empty.loc[1, "region"] = np.nan
        nodes, rels = kg.assemble(empty, FLAT_CFG, "f")
        self.assertEqual([r["b"] for r in rels if r["a"] == "f|Employee|2" and r["type"] == "HAS_REGION"], [])
        self.assertNotIn("f|Region|nan", nodes)
        self.assertTrue(kg.evaluate(nodes, rels, empty, FLAT_CFG)["passed"])


class TestGraphIndex(unittest.TestCase):
    def setUp(self):
        self.g = kg.GraphIndex(*kg.assemble(yearly(), CFG, "t"))

    def test_reads(self):
        g = self.g
        self.assertEqual(g.attributes(1), {"region": "r1", "previous_year_rating": 3.0})
        self.assertEqual(g.entities(1), {"department": "Legal", "education": "Bachelor"})         # jabatan dinamis tidak ikut
        self.assertEqual(g.years(1), [{"year": 0, "year_index": 0, "job_level": 1, "kpi_this_year": "3", "job_title": "Associate"},
                                      {"year": 1, "year_index": 1, "job_level": 1, "kpi_this_year": "3.5", "job_title": "Associate"},
                                      {"year": 2, "year_index": 2, "job_level": 2, "kpi_this_year": "4", "job_title": "Officer"}])
        self.assertEqual(g.rows(2)[1], {"region": "r2", "department": "Legal", "key_skill": "contracts", "education": "Master",
                                        "year_index": 1, "job_level": 1, "kpi_this_year": "not_evaluated", "job_title": "Associate"})

    def test_years_are_sorted_whatever_the_relation_order(self):
        nodes, rels = kg.assemble(yearly(), CFG, "t")
        g = kg.GraphIndex(nodes, rels[::-1])
        self.assertEqual([y["year"] for y in g.years(1)], [0, 1, 2])

    def test_link_entity_properties_reach_year_rows(self):
        cfg = {**CFG, "entities": {k: v for k, v in CFG["entities"].items() if k != "job_level"},
               "between": [CFG["between"][0]], "year_nodes": {"columns": ["kpi_this_year"], "link": "job_title"},
               "entity_properties": {"department": ["key_skill"], "job_title": ["job_level"]}}
        g = kg.GraphIndex(*kg.assemble(yearly(), cfg, "t"))
        self.assertEqual(g.years(1)[2], {"year": 2, "year_index": 2, "kpi_this_year": "4", "job_title": "Officer", "job_level": 2})
        self.assertTrue(kg.evaluate(*kg.assemble(yearly(), cfg, "t"), yearly(), cfg)["passed"])

    def test_rows_without_year_nodes_leave_out_dynamic_entities(self):
        g = kg.GraphIndex(*kg.assemble(yearly(), {k: v for k, v in CFG.items() if k != "year_nodes"}, "t"))
        self.assertEqual(g.rows(1), [{"region": "r1", "previous_year_rating": 3.0, "department": "Legal", "key_skill": "contracts", "education": "Bachelor"}])

    def test_table_round_trip(self):
        d = yearly()
        allowed = [c for c in COLUMNS if c != "gender"]
        table = self.g.table("employee_id")
        self.assertEqual(set(table.columns), set(allowed))
        expected = d.sort_values(["employee_id", "year_index"]).reset_index(drop=True)[allowed]
        pd.testing.assert_frame_equal(table[allowed], expected, check_dtype=False)
        flat_table = kg.GraphIndex(*kg.assemble(flat(), FLAT_CFG, "f")).table("employee_id")
        pd.testing.assert_frame_equal(flat_table[list(flat().columns.drop("gender"))], flat().drop(columns=["gender"]), check_dtype=False)

    def test_indirect_entities_reach_rows_through_links(self):
        cfg = {**CFG, "year_nodes": {"columns": ["kpi_this_year"], "link": "job_title"}}       # level hanya lewat jabatan
        g = kg.GraphIndex(*kg.assemble(yearly(), cfg, "t"))
        self.assertEqual(g.indirect, {"job_level"})
        self.assertEqual(self.g.indirect, {"job_level"})
        self.assertEqual(g.years(1)[2], {"year": 2, "year_index": 2, "kpi_this_year": "4", "job_title": "Officer", "job_level": 2})
        allowed = [c for c in COLUMNS if c != "gender"]
        expected = yearly().sort_values(["employee_id", "year_index"]).reset_index(drop=True)[allowed]
        pd.testing.assert_frame_equal(g.table("employee_id")[allowed], expected, check_dtype=False)

    def test_indirect_values_never_override_and_ambiguous_ones_are_skipped(self):
        nodes, rels = kg.assemble(yearly(), CFG, "t")
        nodes["t|EmployeeYear|1|2"]["props"]["job_level"] = 9                             # nilai tahunan menang atas nilai lewat jabatan
        self.assertEqual(kg.GraphIndex(nodes, rels).years(1)[2]["job_level"], 9)
        d = yearly()
        d.loc[(d.employee_id == 2) & (d.year_index == 1), "job_level"] = 2                # Associate kini punya dua level
        cfg = {**CFG, "year_nodes": {"columns": ["kpi_this_year"], "link": "job_title"}}
        g = kg.GraphIndex(*kg.assemble(d, cfg, "t"))
        self.assertNotIn("job_level", g.years(1)[0])
        self.assertEqual(g.years(1)[2]["job_level"], 2)
        flat_cfg = {"id_column": "employee_id", "forbidden": ["gender"],
                    "entities": {"department": {"label": "Department", "direct": True, "dynamic": False},
                                 "education": {"label": "Education", "direct": False, "dynamic": False}},
                    "between": [("department", "education", "offers")]}
        g = kg.GraphIndex(*kg.assemble(flat(), flat_cfg, "f"))
        self.assertEqual(g.rows(3)[0]["education"], "Unknown")                             # HR hanya satu pendidikan
        self.assertNotIn("education", g.rows(1)[0])                                        # Legal dua pendidikan
        reverse = {**flat_cfg, "between": [("education", "department", "offered_by")]}     # arah relasi tidak berpengaruh
        self.assertEqual(kg.GraphIndex(*kg.assemble(flat(), reverse, "f")).rows(3)[0]["education"], "Unknown")

    def test_linked_employees_and_peers(self):
        g = self.g
        self.assertEqual(g.employees_linked("department", "Legal"), [1, 2])
        self.assertEqual(g.employees_linked("job_title", "Officer"), [1])
        self.assertEqual(g.employees_linked("job_level", 2), [])                     # level hanya lewat jabatan
        self.assertEqual(g.employees_linked("department", "Finance"), [])
        self.assertEqual(g.peers(1, "department"), [2])
        self.assertEqual(g.peers(3, "department"), [])
        self.assertEqual(g.peers(1, "job_title"), [])                                # jabatan dinamis bukan entitas tetap

    def test_linked_through_year_nodes_only(self):
        cfg = {**CFG, "entities": {**CFG["entities"], "job_title": {"label": "JobTitle", "direct": False, "dynamic": True}}}
        g = kg.GraphIndex(*kg.assemble(yearly(), cfg, "t"))
        self.assertEqual(g.employees_linked("job_title", "Associate"), [1, 2])
        self.assertEqual(g.indirect, {"job_level"})                                    # jabatan tercapai lewat node tahun

    def test_recoverable(self):
        found = self.g.recoverable(1, {"job_level"})
        self.assertIn((None, "region", kg.value_key("r1")), found)
        self.assertIn((None, "key_skill", kg.value_key("contracts")), found)
        self.assertIn((2, "job_title", kg.value_key("Officer")), found)
        self.assertIn((1, "job_title", kg.value_key("Associate")), found)              # dari rentang relasi dinamis
        self.assertIn((2, "job_level", kg.value_key(2)), found)
        self.assertNotIn((None, "gender", kg.value_key("m")), found)
        self.assertNotIn((0, "job_level", kg.value_key(2)), self.g.recoverable(1, ()))
        no_years = kg.GraphIndex(*kg.assemble(yearly(), {k: v for k, v in CFG.items() if k != "year_nodes"}, "t"))
        self.assertIn((1, "year_index", kg.value_key(1)), no_years.recoverable(1, (), "year_index"))     # dari rentang relasi dinamis
        self.assertNotIn((1, "year_index", kg.value_key(1)), no_years.recoverable(1, ()))


class TestEvaluate(unittest.TestCase):
    def setUp(self):
        self.df = yearly()
        self.nodes, self.rels = kg.assemble(self.df, CFG, "t")

    def run_eval(self, nodes=None, rels=None, df=None, cfg=CFG):
        return kg.evaluate(self.nodes if nodes is None else nodes, self.rels if rels is None else rels, self.df if df is None else df, cfg)

    def test_clean_graph_passes(self):
        result = self.run_eval()
        self.assertEqual(result, {"employees": 3, "employees_not_in_data": 0, "coverage": 1.0, "facts_checked": result["facts_checked"],
                                  "precision": 1.0, "wrong_facts": 0, "between_relations": 10, "between_relations_correct": 10,
                                  "forbidden_leaked": 0, "unknown_attributes": 0, "passed": True})
        self.assertGreater(result["facts_checked"], 40)
        flat_result = kg.evaluate(*kg.assemble(flat(), FLAT_CFG, "f"), flat(), FLAT_CFG)
        self.assertTrue(flat_result["passed"])

    def changed(self, uid, **props):
        nodes = copy.deepcopy(self.nodes)
        nodes[uid]["props"].update(props)
        return self.run_eval(nodes=nodes)

    def test_wrong_facts(self):
        for uid, props in [("t|EmployeeYear|1|1", {"kpi_this_year": "9"}), ("t|Employee|1", {"region": "r9"}),
                           ("t|Department|Legal", {"key_skill": "x"}), ("t|Employee|2", {"previous_year_rating": 3.0}),
                           ("t|EmployeeYear|1|9", None)]:
            if props is None:
                nodes, rels = copy.deepcopy(self.nodes), list(self.rels)
                nodes[uid] = {"label": "EmployeeYear", "props": {"uid": uid, "dataset": "t", "employee_id": 1, "year": 9, "job_level": 1}}
                rels.append({"a": "t|Employee|1", "b": uid, "la": "Employee", "lb": "EmployeeYear", "type": "HAS_YEAR", "props": {}})
                result = self.run_eval(nodes=nodes, rels=rels)
            else:
                result = self.changed(uid, **props)
            self.assertEqual((result["wrong_facts"], result["passed"]), (1, False), uid)

    def test_wrong_relations_to_entities(self):
        def swap(a, b, new_b):
            rels = copy.deepcopy(self.rels)
            r = rel(rels, a, b, rels and next(x["type"] for x in rels if x["a"].endswith(a) and x["b"].endswith(b)))[0]
            r["b"] = new_b
            return self.run_eval(rels=rels)
        self.assertGreater(swap("Employee|1", "Department|Legal", "t|Department|HR")["wrong_facts"], 0)
        self.assertGreater(swap("EmployeeYear|1|2", "JobTitle|Officer", "t|JobTitle|Associate")["wrong_facts"], 0)
        rels = copy.deepcopy(self.rels)
        rel(rels, "Employee|1", "JobTitle|Associate", "HAS_JOBTITLE")[0]["props"]["end_year"] = 2
        self.assertEqual(self.run_eval(rels=rels)["wrong_facts"], 1)
        rels = copy.deepcopy(self.rels)
        rel(rels, "Employee|1", "JobTitle|Associate", "HAS_JOBTITLE")[0]["b"] = "t|JobTitle|HR Officer"
        self.assertGreaterEqual(self.run_eval(rels=rels)["wrong_facts"], 1)

    def test_coverage_drops_when_information_is_missing(self):
        rels = [r for r in self.rels if r["b"] != "t|EmployeeYear|2|1"]
        result = self.run_eval(rels=rels)
        self.assertLess(result["coverage"], 1.0)
        self.assertFalse(result["passed"])
        cfg = {k: v for k, v in CFG.items() if k != "entity_properties"}               # key_skill menjadi atribut karyawan
        nodes, rels = kg.assemble(self.df, cfg, "t")
        self.assertTrue(kg.evaluate(nodes, rels, self.df, cfg)["passed"])
        rels = [r for r in rels if not (r["a"] == "t|Employee|1" and r["type"] == "HAS_DEPARTMENT")]
        self.assertLess(kg.evaluate(nodes, rels, self.df, cfg)["coverage"], 1.0)     # departemen lewat jabatan tidak dihitung: bukan entitas tidak langsung
        nodes = copy.deepcopy(self.nodes)
        del nodes["t|Employee|3"]
        self.assertEqual(self.run_eval(nodes=nodes, rels=[r for r in self.rels if "Employee|3" not in r["a"]])["employees"], 2)
        no_years = {k: v for k, v in CFG.items() if k != "year_nodes"}
        result = kg.evaluate(*kg.assemble(self.df, no_years, "t"), self.df, no_years)
        self.assertLess(result["coverage"], 1.0)                                       # kpi tahunan tidak ada di graf

    def test_indirect_entities_are_read_two_steps_away(self):
        cfg = {k: v for k, v in CFG.items() if k != "year_nodes"}
        df = self.df.drop(columns=["kpi_this_year"])
        nodes, rels = kg.assemble(df, cfg, "t")
        self.assertTrue(kg.evaluate(nodes, rels, df, cfg)["passed"])
        without_levels = [r for r in rels if r["type"] != "HAS_LEVEL"]
        self.assertLess(kg.evaluate(nodes, without_levels, df, cfg)["coverage"], 1.0)
        direct_levels = {**cfg, "entities": {**cfg["entities"], "job_level": {"label": "Level", "direct": True, "dynamic": True}}}
        self.assertLess(kg.evaluate(nodes, without_levels, df, direct_levels)["coverage"], 1.0)

    def test_empty_cells_need_no_representation(self):
        result = self.run_eval()
        self.assertEqual(result["coverage"], 1.0)                                       # rating karyawan 2 kosong
        self.assertNotIn("previous_year_rating", self.nodes["t|Employee|2"]["props"])

    def test_forbidden_and_unknown_attributes(self):
        result = self.changed("t|Employee|1", gender="m")
        self.assertEqual((result["forbidden_leaked"], result["unknown_attributes"], result["wrong_facts"], result["passed"]), (1, 0, 0, False))
        result = self.changed("t|EmployeeYear|1|0", hobby="chess")
        self.assertEqual((result["forbidden_leaked"], result["unknown_attributes"], result["passed"]), (0, 1, False))
        nodes = copy.deepcopy(self.nodes)
        nodes["t|Gender|m"] = {"label": "Gender", "props": {"uid": "t|Gender|m", "dataset": "t", "value": "m", "source_column": "gender"}}
        self.assertEqual(self.run_eval(nodes=nodes)["forbidden_leaked"], 1)

    def test_between_relations(self):
        for a, b, kind in [("t|JobTitle|Associate", "t|Department|HR", "PART_OF"), ("t|JobTitle|Officer", "t|JobTitle|Associate", "PROMOTED_TO"),
                           ("t|JobTitle|Associate", "t|Level|2", "HAS_LEVEL")]:
            rels = self.rels + [{"a": a, "b": b, "la": "x", "lb": "y", "type": kind, "props": {"weight": 1}}]
            result = self.run_eval(rels=rels)
            self.assertEqual((result["between_relations"], result["between_relations_correct"], result["passed"]), (11, 10, False), kind)

    def test_extra_employee(self):
        nodes = copy.deepcopy(self.nodes)
        nodes["t|Employee|99"] = {"label": "Employee", "props": {"uid": "t|Employee|99", "dataset": "t", "employee_id": 99}}
        result = self.run_eval(nodes=nodes)
        self.assertEqual((result["employees_not_in_data"], result["coverage"], result["passed"]), (1, 1.0, False))

    def test_empty_data(self):
        result = kg.evaluate({}, [], self.df.iloc[:0], CFG)
        self.assertEqual((result["coverage"], result["precision"], result["passed"]), (0.0, None, False))


class FakeResult:
    def __init__(self, c):
        self.c = c

    def single(self):
        return {"c": self.c}


class FakeSession:
    def __init__(self, log):
        self.log = log

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def run(self, query, **params):
        self.log.append((query, params))
        return FakeResult(len(self.log))


class FakeDriver:
    def __init__(self):
        self.log, self.databases, self.closed = [], [], False

    def close(self):
        self.closed = True

    def session(self, database):
        self.databases.append(database)
        return FakeSession(self.log)


class TestNeo4jStore(unittest.TestCase):
    def setUp(self):
        self.nodes, self.rels = kg.assemble(yearly(), CFG, "t")

    def test_load_batches_and_order(self):
        driver = FakeDriver()
        neo4j_store.load_graph(driver, self.nodes, self.rels, "t", clear=True, batch=3, database="hr")
        queries = [q for q, _ in driver.log]
        self.assertEqual(driver.databases, ["hr"])
        self.assertEqual(queries[0], "MATCH (n {dataset: $d}) DETACH DELETE n")
        self.assertEqual(driver.log[0][1], {"d": "t"})
        constraints = [q for q in queries if q.startswith("CREATE CONSTRAINT")]
        self.assertEqual(len(constraints), 6)
        self.assertIn("(n:`Department`)", constraints[0])
        merged = [p["rows"] for q, p in driver.log if q.startswith("UNWIND $rows AS r MERGE (n:")]
        self.assertEqual(sum(len(r) for r in merged), len(self.nodes))
        self.assertTrue(all(len(r) <= 3 for r in merged))
        linked = [(q, p["rows"]) for q, p in driver.log if "MERGE (a)-[x:" in q]
        self.assertEqual(sum(len(r) for _, r in linked), len(self.rels))
        self.assertTrue(any("(a:`Employee`" in q and "(b:`EmployeeYear`" in q and "[x:`HAS_YEAR`]" in q for q, _ in linked))
        self.assertLess(max(i for i, q in enumerate(queries) if "MERGE (n:" in q), min(i for i, q in enumerate(queries) if "MERGE (a)" in q))

    def test_no_clear_by_default_and_invalid_names(self):
        driver = FakeDriver()
        neo4j_store.load_graph(driver, self.nodes, self.rels, "t")
        self.assertFalse(any("DETACH DELETE" in q for q, _ in driver.log))
        bad = copy.deepcopy(self.nodes)
        bad["x"] = {"label": "Bad Label", "props": {}}
        with self.assertRaisesRegex(ValueError, "Bad Label"):
            neo4j_store.load_graph(FakeDriver(), bad, [], "t")
        bad_rel = [{**self.rels[0], "type": "HAS-X"}]
        with self.assertRaisesRegex(ValueError, "HAS-X"):
            neo4j_store.load_graph(FakeDriver(), self.nodes, bad_rel, "t")

    def test_count(self):
        driver = FakeDriver()
        self.assertEqual(neo4j_store.count_graph(driver, "t", database="hr"), (1, 2))
        self.assertEqual(driver.log[0][1], {"d": "t"})
        self.assertIn("-[r]->", driver.log[1][0])

    def test_settings_from_env(self):
        values = {"NEO4J_URI": "bolt://x", "NEO4J_USER": "u", "NEO4J_PASSWORD": "p", "NEO4J_DATABASE": None}
        with mock.patch("agentic_ds.common.llm.find_setting", side_effect=values.get):
            self.assertEqual(neo4j_store.settings_from_env(), {"uri": "bolt://x", "user": "u", "password": "p", "database": "neo4j"})
        for missing in ("NEO4J_URI", "NEO4J_USER", "NEO4J_PASSWORD"):
            with self.subTest(missing=missing), mock.patch("agentic_ds.common.llm.find_setting", side_effect={**values, missing: None}.get):
                self.assertIsNone(neo4j_store.settings_from_env())

    SETTINGS = {"uri": "bolt://x", "user": "u", "password": "p", "database": "hr"}

    def test_replace_graph(self):
        with self.assertRaisesRegex(RuntimeError, "NEO4J_URI"):                                  # Neo4j wajib: tanpa kredensial bukan uji kering
            neo4j_store.replace_graph(None, self.nodes, self.rels, "t")
        driver = FakeDriver()
        with mock.patch.object(neo4j_store, "open_driver", return_value=driver) as opened:
            r = neo4j_store.replace_graph(self.SETTINGS, self.nodes, self.rels, "t")
        opened.assert_called_once_with("bolt://x", "u", "p")
        self.assertEqual(driver.log[0], ("MATCH (n {dataset: $d}) DETACH DELETE n", {"d": "t"}))           # ruang nama dikosongkan dulu
        self.assertEqual(set(driver.databases), {"hr"})
        self.assertEqual(r, {"namespace": "t", "database": "hr", "neo4j_nodes": len(driver.log) - 1, "neo4j_relations": len(driver.log)})
        self.assertTrue(driver.closed)
        broken = FakeDriver()
        broken.session = mock.Mock(side_effect=RuntimeError("putus"))
        with mock.patch.object(neo4j_store, "open_driver", return_value=broken), self.assertRaises(RuntimeError):
            neo4j_store.replace_graph(self.SETTINGS, self.nodes, self.rels, "t")
        self.assertTrue(broken.closed)                                                         # koneksi ditutup walau gagal

    def test_store_read_verify_and_delete(self):
        """Lewat Neo4j tiruan: graf yang disimpan terbaca kembali sama persis; perubahan apa pun ditolak pencocok."""
        fake_neo4j.SERVER.clear()
        self.addCleanup(fake_neo4j.SERVER.clear)
        nodes, rels = copy.deepcopy(self.nodes), copy.deepcopy(self.rels)
        uid = next(iter(nodes))
        nodes[uid]["props"]["kosong"] = None                                                   # Neo4j tidak menyimpan null
        neo4j_store.replace_graph(self.SETTINGS, nodes, rels, "t")
        neo4j_store.replace_graph(self.SETTINGS, *kg.assemble(yearly(), CFG, "lain"), "lain")
        got_nodes, got_rels = neo4j_store.verified_graph(self.SETTINGS, "t", nodes, rels)
        self.assertEqual((len(got_nodes), len(got_rels)), (len(self.nodes), len(self.rels)))
        self.assertEqual(got_nodes[uid]["label"], self.nodes[uid]["label"])
        self.assertNotIn("kosong", got_nodes[uid]["props"])
        changed = copy.deepcopy(nodes)
        changed[uid]["props"]["value"] = "lain"
        fewer = {k: v for k, v in nodes.items() if k != uid}
        relabel = copy.deepcopy(nodes)
        relabel[uid]["label"] = "Other"
        more_rels = rels + [{**rels[0], "type": "EXTRA"}]
        rel_props = [{**r, "props": {**r["props"], "w": 1}} if i == 0 else r for i, r in enumerate(rels)]
        for name, (n, r), text in [("nilai", (changed, rels), "1 changed"), ("node hilang", (fewer, rels), "1 extra"),
                                   ("label", (relabel, rels), "1 changed"), ("relasi lebih", (nodes, more_rels), f"{len(rels)} vs {len(rels) + 1} relations"),
                                   ("properti relasi", (nodes, rel_props), "relations")]:
            with self.subTest(name=name), self.assertRaisesRegex(neo4j_store.GraphMismatch, text):
                neo4j_store.verified_graph(self.SETTINGS, "t", n, r)
        with self.assertRaisesRegex(neo4j_store.GraphMismatch, f"0 vs {len(self.nodes)} nodes"):
            neo4j_store.verified_graph(self.SETTINGS, "kosong", nodes, rels)
        with self.assertRaisesRegex(RuntimeError, "NEO4J_URI"):
            neo4j_store.fetch_graph(None, "t")

    def test_connection_problem(self):
        self.assertIn("NEO4J_URI", neo4j_store.connection_problem(None))
        self.assertIsNone(neo4j_store.connection_problem(self.SETTINGS))
        fake_neo4j.SERVER.fail = OSError("connection refused")
        self.addCleanup(fake_neo4j.SERVER.clear)
        self.assertEqual(neo4j_store.connection_problem(self.SETTINGS), "Neo4j cannot be reached at bolt://x: OSError: connection refused")

    def test_tests_never_reach_real_neo4j(self):
        """Pengaman `tests/__init__.py`: kredensial palsu di lingkungan dan Neo4j tiruan, apa pun isi `.env`."""
        self.assertEqual(neo4j_store.settings_from_env()["uri"], fake_neo4j.FAKE_SETTINGS["NEO4J_URI"])
        self.assertIs(neo4j_store.open_driver.__self__, fake_neo4j.SERVER)

    def test_open_driver_imports_lazily(self):
        calls = []

        class Driver:
            def verify_connectivity(self):
                calls.append("verified")

        fake = types.SimpleNamespace(GraphDatabase=types.SimpleNamespace(driver=lambda uri, auth: calls.append((uri, auth)) or Driver()))
        saved = sys.modules.get("neo4j")
        sys.modules["neo4j"] = fake
        try:
            tests.REAL_OPEN_DRIVER("bolt://x", "u", "p")
        finally:
            if saved is None:
                del sys.modules["neo4j"]
            else:
                sys.modules["neo4j"] = saved
        self.assertEqual(calls, [("bolt://x", ("u", "p")), "verified"])


if __name__ == "__main__":
    unittest.main()
