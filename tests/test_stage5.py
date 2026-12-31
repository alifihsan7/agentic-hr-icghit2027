"""Uji tahap 5: kolom terlarang, graf acuan dataset utama, dan penyambungan agen (data sintetis, klien palsu)."""
import collections
import os
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from agentic_ds.common import knowledge_graph as kg
from agentic_ds.common.llm import Response
from tests.fake_llm import FakeProvider
from agentic_ds.stages.stage3_enrichment import enrichment as rt
from agentic_ds.stages.stage5_knowledge_transformation import graph as R
from tests.test_kt_agent import config_args
from tests.test_stage4_validation import COLUMNS_ROUND1 as RET_COLUMNS, VALUES_ROUND1 as RET_VALUES, enriched


def reference_graph(df):
    """Graf acuan dari tabel masukan graf (`graph_table`)."""
    return kg.assemble(df, R.REFERENCE_CONFIG, "main_reference")


def same_graph(a, b):
    """Isi node dan relasi sama, tanpa memandang ruang nama."""
    strip = lambda uid: uid.split("|", 1)[1]
    nodes = lambda n: {strip(u): (v["label"], {k: x for k, x in v["props"].items() if k not in ("uid", "dataset")}) for u, v in n.items()}
    rels = lambda r: sorted((strip(x["a"]), strip(x["b"]), x["type"], tuple(sorted(x["props"].items()))) for x in r)
    return nodes(a[0]) == nodes(b[0]) and rels(a[1]) == rels(b[1])


def round_trip(nodes, rels, df, forbidden, id_column, order):
    allowed = [c for c in df.columns if c not in forbidden and df[c].notna().any()]          # kolom konteks kosong tidak masuk graf
    table = kg.GraphIndex(nodes, rels).table(id_column)
    expected = df.sort_values(order).reset_index(drop=True)[allowed]
    return set(table.columns) == set(allowed), [c for c in allowed if not ((expected[c] == table[c].astype(expected[c].dtype)) | (expected[c].isna() & table[c].isna())).all()]


def calls(*pairs):
    return Response(tool_calls=[{"name": name, "args": args} for name, args in pairs])


class TestRetention(unittest.TestCase):
    def setUp(self):
        self.df = R.graph_table(rt.development_indicators(enriched()))

    def test_forbidden_columns(self):
        expected = {"Attrition", "Age", "Gender", "MaritalStatus", *rt.UNSOURCED_COLUMNS, *rt.INDEX_COLUMNS, *rt.PROGRAM_COLUMNS}
        self.assertEqual(set(R.FORBIDDEN), expected)
        self.assertEqual(len(R.FORBIDDEN), 13)
        self.assertEqual(set(R.REFERENCE_CONFIG["forbidden"]), expected)
        self.assertFalse(set(R.REFERENCE_CONFIG["entities"]) & expected)

    def test_reference_graph(self):
        nodes, rels = reference_graph(self.df)
        labels = collections.Counter(v["label"] for v in nodes.values())
        positions = self.df[R.POSITION].nunique()
        self.assertEqual((labels["Employee"], labels["Department"], labels["CareerPhase"], labels["JobPosition"], labels["JobLevel"]),
                         (60, 3, 2, positions, self.df["JobLevel"].nunique()))
        self.assertEqual(set(labels), {"Employee", "Department", "JobRole", "JobPosition", "JobLevel", "EducationField", "CareerPhase", *R.SATISFACTION})
        types = collections.Counter(r["type"] for r in rels)
        self.assertEqual((types["HAS_DEPARTMENT"], types["PART_OF"]), (60, len(self.df[["JobRole", "Department"]].drop_duplicates())))
        self.assertEqual((types["HAS_JOBPOSITION"], types["HAS_JOBLEVEL"], types["IS_ROLE"], types["IN_DEPARTMENT"], types["HAS_LEVEL"]),
                         (60, 60, positions, positions, len(self.df[[R.POSITION, "JobLevel"]].drop_duplicates())))
        self.assertTrue(kg.evaluate(nodes, rels, self.df, R.REFERENCE_CONFIG)["passed"])
        self.assertEqual(round_trip(nodes, rels, self.df, R.FORBIDDEN, R.ID, R.ID), (True, []))
        self.assertTrue(next(iter(nodes)).startswith("main_reference|"))
        keys = {k for v in nodes.values() for k in v["props"]} | {v["props"].get("source_column") for v in nodes.values()}
        self.assertFalse(keys & set(R.FORBIDDEN))

    def test_agent_reproduces_reference_and_refuses_label(self):
        args = config_args(R.REFERENCE_CONFIG)
        script = [calls(("schema_profile", {})), calls(("propose_config", {"entities": [{"column": "Attrition", "label": "Attrition"}]})),
                  calls(("propose_config", args), ("assemble_graph", {}), ("evaluate_graph", {})), calls(("finish", {"summary": "s"}))]
        client = FakeProvider(script)
        t, meta = R.run_agent("r", self.df, client, Path(tempfile.mkdtemp()), pause=0)
        self.assertEqual(meta["status"], "finished")
        self.assertTrue(t.evaluation["passed"])
        self.assertTrue(same_graph((t.nodes, t.rels), reference_graph(self.df)))
        self.assertEqual(t.rejections[0]["column"], "Attrition")
        self.assertFalse(t.s.temporal)
        self.assertEqual(client.systems[0].split("\n")[0], R.INTRO)
        self.assertIn(R.GOAL, client.prompts[0])

    def test_context_is_a_property_of_the_job_position(self):
        rec = {"department": "Sales", "job_role": "Sales Executive", "occupation_code": "41-4011.00", "occupation_title": "Sales Reps", "market_trend": "stable",
               "projected_growth": "Slower than average (1% to 2%)", "key_competencies": [{"item": "Sales and Marketing"}, {"item": "English Language"}],
               "typical_next_roles": [{"item": "Sales Managers"}], "training_types": [{"category": "technical"}, {"category": "sales_customer"}],
               "typical_education": {"item": "Bachelor"}, "source_url": "https://www.onetonline.org/link/summary/41-4011.00", "retrieved_date": "2026-11-28"}
        df = R.graph_table(rt.development_indicators(enriched()), {"records": [rec]})
        nodes, rels = reference_graph(df)
        node = nodes["main_reference|JobPosition|Sales|Sales Executive"]["props"]
        self.assertEqual((node["occupation_code"], node["market_trend"], node["key_competencies"], node["training_types"], node["typical_education"]),
                         ("41-4011.00", "stable", "Sales and Marketing; English Language", "technical; sales_customer", "Bachelor"))
        other = [v["props"] for v in nodes.values() if v["label"] == "JobPosition" and v["props"]["value"] != "Sales|Sales Executive"]
        self.assertTrue(other and all("occupation_code" not in p for p in other))                       # pasangan tanpa catatan tanpa konteks
        table = kg.GraphIndex(nodes, rels).table(R.ID).set_index(R.ID)
        sales = df.loc[(df["Department"] == "Sales") & (df["JobRole"] == "Sales Executive"), R.ID]
        self.assertEqual(set(table.loc[sales, "market_trend"]), {"stable"})                             # dibaca per karyawan lewat JobPosition
        self.assertTrue(table.drop(sales)["market_trend"].isna().all())
        self.assertEqual(round_trip(nodes, rels, df, R.FORBIDDEN, R.ID, R.ID), (True, []))
        self.assertIn("market_trend", R.setup(df).required_columns)
        self.assertNotIn("market_trend", R.setup(self.df).required_columns)                            # tanpa tabel konteks tidak diwajibkan

    def test_graph_carries_the_columns_both_analyses_read(self):
        """Pada data satu baris per karyawan kolom yang bukan entitas menjadi atribut karyawan, jadi kolom wajib selalu terbaca;
        `required_columns` tetap dikirim ke evaluasi agen sebagai pengaman."""
        table = kg.GraphIndex(*reference_graph(self.df)).table(R.ID)
        self.assertTrue({"JobLevel", "TrainingTimesLastYear", R.POSITION, *rt.DEVELOPMENT_INDICATORS} <= set(R.REQUIRED_COLUMNS))
        self.assertEqual([c for c in R.REQUIRED_COLUMNS if c not in table.columns], [])
        self.assertEqual(R.setup(self.df).required_columns, R.REQUIRED_COLUMNS)

    def test_setup(self):
        s = R.setup(self.df)
        self.assertEqual((s.id_column, s.dataset, s.temporal), (R.ID, "retention", False))
        self.assertNotIn("load_neo4j", R.GOAL)


def round1_retention(w):
    d = pd.read_csv(w / "output/tahap3_enrichment/retention/Dataset_2_enriched_v3.csv").rename(columns=RET_COLUMNS)
    for c in ("career_phase", "market_demand_index", *rt.INDEX_COLUMNS, "recommended_retention_program", "supporting_program", "review_status"):
        d[c] = d[c].map(lambda x: RET_VALUES.get(x, x))
    return d


@unittest.skipUnless(os.environ.get("AGENTIC_DS_RISET_WORKFLOW"), "set AGENTIC_DS_RISET_WORKFLOW ke riset/Workflow untuk uji data nyata")
class TestRound1Data(unittest.TestCase):
    """Data terkunci putaran pertama dengan nama dan nilai dipetakan: graf = graf putaran pertama ditambah JobPosition dan JobLevel, tabel dari graf sama."""

    def test_retention(self):
        d = R.graph_table(round1_retention(Path(os.environ["AGENTIC_DS_RISET_WORKFLOW"])))
        nodes, rels = reference_graph(d)
        positions, levels, ladder = d[R.POSITION].nunique(), d["JobLevel"].nunique(), len(d[[R.POSITION, "JobLevel"]].drop_duplicates())
        self.assertEqual((positions, levels), (11, 5))
        added_nodes, added_rels = positions + levels, 2 * len(d) + 2 * positions + ladder            # karyawan -> posisi dan level; is_role, in_department, has_level
        self.assertEqual((len(nodes), len(rels)), (1509 + added_nodes, 13241 + added_rels))          # graf putaran pertama + bagian baru
        self.assertTrue(kg.evaluate(nodes, rels, d, R.REFERENCE_CONFIG)["passed"])
        self.assertEqual(round_trip(nodes, rels, d, R.FORBIDDEN, R.ID, R.ID), (True, []))


if __name__ == "__main__":
    unittest.main()
