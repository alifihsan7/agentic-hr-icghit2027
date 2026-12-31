"""Uji Enrichment fase 2 (stage3_enrichment/external_context.py) tanpa jaringan: halaman O*NET disajikan dari data uji.

Halaman tiap kode dibuat dari potongan halaman asli 11-2022 (CC BY 4.0) dengan kode diganti, jadi isinya sama untuk semua kode; yang
diuji adalah alat, pemeriksa, dan tabel, bukan mutu konteks."""
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from agentic_ds.common import web_page as wp
from agentic_ds.common.llm import Response
from tests.fake_llm import FakeProvider
from agentic_ds.stages.stage3_enrichment import external_context as xc
from agentic_ds.stages.stage3_enrichment import onet

PAGE = (Path(__file__).resolve().parent / "data" / "onet_11-2022_summary.html").read_text(encoding="utf-8")
PARSED = onet.parse_summary(PAGE)
TRAINING = [{"category": "technical", "evidence": PARSED["job_zone"]["Job Training"]}]


def fetch(url, fail=()):
    code = url.rsplit("/", 1)[1]
    if code in fail:
        raise wp.PageError("HTTP 503")
    return {"url": url, "html": PAGE.replace("11-2022.00", code), "retrieved_date": "2026-11-28"}


def employees():
    rows = []
    for i, (dept, role, level, edu) in enumerate([("Sales", "Manager", 4, 3), ("Sales", "Manager", 5, 4), ("Sales", "Sales Executive", 2, 3),
                                                  ("Human Resources", "Manager", 4, 2)]):
        rows.append({"EmployeeNumber": i + 1, "Attrition": "Yes", "Age": 40, "Gender": "Male", "MaritalStatus": "Single", "Department": dept,
                     "JobRole": role, "JobLevel": level, "Education": edu, "EducationField": "Marketing", "TotalWorkingYears": 10 + i})
    return pd.DataFrame(rows)


def call(name, **args):
    return Response(tool_calls=[{"name": name, "args": args}])


MATCHES = {("Sales", "Manager"): "11-2022", ("Sales", "Sales Executive"): "41-4011", ("Human Resources", "Manager"): "11-3121"}


class TestPairs(unittest.TestCase):
    def test_job_levels_and_key(self):
        self.assertEqual(xc.job_levels(employees()), {("Human Resources", "Manager"): [4, 4], ("Sales", "Manager"): [4, 5], ("Sales", "Sales Executive"): [2, 2]})
        self.assertEqual(xc.pair_key("Sales", "Manager"), "Sales|Manager")


class TestLockedMatches(unittest.TestCase):
    def test_save_and_load(self):
        pairs = list(MATCHES)
        with tempfile.TemporaryDirectory() as t:
            f = xc.save_matches(Path(t) / "m.json", MATCHES, "peneliti 2026-11-28")
            self.assertEqual(json.loads(f.read_text(encoding="utf-8"))["decided_by"], "peneliti 2026-11-28")
            self.assertEqual(xc.load_matches(f, pairs), {k: onet.normalize_code(v) for k, v in MATCHES.items()})
            with self.assertRaisesRegex(ValueError, "missing"):
                xc.load_matches(f, pairs + [("Sales", "Sales Representative")])
            with self.assertRaisesRegex(ValueError, "unknown"):
                xc.load_matches(f, pairs[:2])
            f.write_text(json.dumps({"matches": [{"department": "Sales", "job_role": "Manager", "code": "bad"}]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                xc.load_matches(f, [("Sales", "Manager")])


class TestContext(unittest.TestCase):
    def tools(self, fail=()):
        return xc.ContextTools(MATCHES, xc.job_levels(employees()), lambda url: fetch(url, fail))

    def good(self, d, r, **kw):
        return {"department": d, "job_role": r, "key_competencies": kw.get("comps", [k["name"] for k in PARSED["knowledge"][:3]]),
                "typical_next_roles": kw.get("roles", [PARSED["related_occupations"][0]["title"]]), "training_types": kw.get("training", TRAINING)}

    def test_record_checks(self):
        t = self.tools()
        self.assertIn("first", t.record_context(**self.good("Sales", "Manager"))["problems"][0])
        page = t.read_context_page("Sales", "Manager")
        self.assertEqual((page["occupation_code"], page["company_job_levels"], page["filled_by_code"]["market_trend"]), ("11-2022.00", [4, 5], "rising"))
        bad = [({"comps": ["Sales and Marketing", "Quantum Physics", "English Language"]}, "is not a Knowledge or Essential Skills name"),
               ({"comps": ["Sales and Marketing", "English Language"]}, "3 to 5 different names"),
               ({"comps": ["Sales and Marketing"] * 3}, "3 to 5 different names"),
               ({"roles": ["Chief Revenue Officer"]}, "is not a Related Occupations title"),
               ({"roles": [r["title"] for r in PARSED["related_occupations"][:4]]}, "1 to 3 different titles"),
               ({"training": [{"category": "soft_skills", "evidence": TRAINING[0]["evidence"]}]}, "must be one of"),
               ({"training": TRAINING * 2}, "given twice"), ({"training": []}, "1 to 6 items"),
               ({"training": [{"category": "leadership", "evidence": "Builds world class leaders"}]}, "training evidence not found"),
               ({"training": ["technical"]}, "must be one of")]
        for change, text in bad:
            with self.subTest(text):
                self.assertTrue(any(text in p for p in t.record_context(**self.good("Sales", "Manager", **change))["problems"]))
        self.assertFalse(t.records)
        self.assertTrue(t.record_context(**self.good("Sales", "Manager"))["accepted"])
        r = t.records[("Sales", "Manager")]
        self.assertEqual((r["market_trend"], r["projected_growth"], r["projection_period"], r["retrieval_path"]), ("rising", "Faster than average (5% to 6%)", "2025-2035", "direct"))
        self.assertEqual(r["typical_education"], {"item": "Bachelor’s degree required", "evidence": "71% responded: Bachelor’s degree required"})
        self.assertTrue(r["key_competencies"][0]["evidence"].startswith("Sales and Marketing — Knowledge of principles"))
        self.assertTrue(r["typical_next_roles"][0]["evidence"].startswith("Related occupation 11-2011.00"))
        self.assertEqual(r["attribution"], onet.ATTRIBUTION)
        self.assertEqual(xc.check_record(r, PARSED, "11-2022.00"), [])
        self.assertIn("unknown pair", t.record_context(**self.good("Legal", "Counsel"))["problems"][0])

    def test_validation_recheck_catches_tampering(self):
        t = self.tools()
        t.read_context_page("Sales", "Manager")
        t.record_context(**self.good("Sales", "Manager"))
        r = t.records[("Sales", "Manager")]
        cases = [({"market_trend": "declining"}, "market_trend or projected_growth"), ({"typical_education": {"item": "Doctor", "evidence": "x"}}, "typical_education"),
                 ({"occupation_code": "41-4011.00"}, "differs from the locked match"),
                 ({"key_competencies": [{"item": "Quantum Physics"}] + r["key_competencies"][1:]}, "is not a Knowledge")]
        for change, text in cases:
            with self.subTest(text):
                self.assertTrue(any(text in p for p in xc.check_record({**r, **change}, PARSED, "11-2022.00")))

    def test_unavailable_finish_and_table(self):
        t = self.tools(fail=("41-4011.00",))
        self.assertFalse(t.mark_unavailable("Sales", "Sales Executive")["accepted"])                 # belum gagal
        self.assertIn("HTTP 503", t.read_context_page("Sales", "Sales Executive")["error"])
        self.assertTrue(t.mark_unavailable("Sales", "Sales Executive")["accepted"])
        self.assertFalse(t.finish("dini")["finished"])
        for d, r in (("Sales", "Manager"), ("Human Resources", "Manager")):
            t.read_context_page(d, r)
            t.record_context(**self.good(d, r))
        self.assertTrue(t.finish("Selesai.")["finished"] and t.done())
        table = xc.context_table(t)
        self.assertEqual((len(table["records"]), table["unavailable"][0]["reason"], table["attribution"]), (2, "HTTP 503", onet.ATTRIBUTION))
        broken = xc.ContextTools(MATCHES, xc.job_levels(employees()), lambda url: {"url": url, "html": PAGE, "retrieved_date": "d"})
        self.assertIn("incomplete", broken.read_context_page("Human Resources", "Manager")["error"])  # 11-3121 diminta, 11-2022 terbaca
        self.assertTrue(broken.mark_unavailable("Human Resources", "Manager")["accepted"])

    def test_top_education(self):
        self.assertIsNone(xc.top_education({"education": []}))
        listed = {"education": [{"percent": None, "level": "A for some jobs"}, {"percent": None, "level": "B for some jobs"}]}
        self.assertEqual(xc.top_education(listed), {"item": "A for some jobs; B for some jobs", "evidence": "listed without percentages: A for some jobs; B for some jobs"})
        mixed = {"education": [{"percent": 20, "level": "A"}, {"percent": 60, "level": "B"}, {"percent": 20, "level": "C"}]}
        self.assertEqual(xc.top_education(mixed)["item"], "B")

    def test_agent_loop(self):
        script = [call("list_pairs")]
        for d, r in MATCHES:
            script += [call("read_context_page", department=d, job_role=r), call("record_context", **self.good(d, r))]
        script.append(call("finish", summary="Tiga pasangan."))
        with tempfile.TemporaryDirectory() as tmp:
            t, meta = xc.run_context("c", MATCHES, xc.job_levels(employees()), FakeProvider(script), tmp, fetch, pause=0)
        self.assertEqual((meta["status"], len(t.records), t.rejections), ("finished", 3, []))


class TestValidationRecheck(unittest.TestCase):
    """Validation memeriksa ulang tabel konteks terhadap tabel padanan dan halaman yang sama (stage4_validation.check_context)."""

    def table(self):
        t = xc.ContextTools(MATCHES, xc.job_levels(employees()), fetch)
        for d, r in MATCHES:
            t.read_context_page(d, r)
            t.record_context(**TestContext.good(None, d, r))
        return xc.context_table(t)

    def test_clean_table_passes(self):
        from agentic_ds.stages.stage4_validation import validation as v
        c = v.check_context(self.table(), {k: onet.normalize_code(x) for k, x in MATCHES.items()}, fetch)
        self.assertEqual((c["pairs"], c["records"], c["unavailable"], c["issues"]), (3, 3, [], {}))

    def test_problems_are_reported_per_pair(self):
        from agentic_ds.stages.stage4_validation import validation as v
        matches = {k: onet.normalize_code(x) for k, x in MATCHES.items()}
        table = self.table()
        sales, executive, hr = table["records"]
        table["records"] = [{**sales, "market_trend": "declining"}, {**executive, "source_url": onet.summary_url("11-2022")},
                            {**hr, "retrieved_date": ""}, {**hr, "department": "Legal", "job_role": "Counsel"}]
        table["unavailable"] = [{"department": hr["department"], "job_role": hr["job_role"], "reason": "x"}]
        c = v.check_context(table, matches, fetch)
        self.assertIn("market_trend or projected_growth differs from the page", c["issues"]["Sales|Manager"])
        self.assertIn("source_url does not match the locked occupation code", c["issues"]["Sales|Sales Executive"])
        self.assertEqual(c["issues"]["Human Resources|Manager"], ["pair is both recorded and marked unavailable"])
        self.assertEqual(c["issues"]["Legal|Counsel"], ["pair is not in the locked match table"])
        table["records"], table["unavailable"] = [], []
        self.assertEqual(v.check_context(table, matches, fetch)["issues"],
                         {xc.pair_key(*k): ["pair has no record and is not marked unavailable"] for k in MATCHES})
        unread = v.check_context(self.table(), matches, lambda url: fetch(url, fail=("41-4011.00",)))
        self.assertEqual(unread["issues"]["Sales|Sales Executive"], ["page could not be read again: HTTP 503"])
        missing_date = self.table()
        missing_date["records"][0]["retrieved_date"] = None
        self.assertIn("retrieved_date is missing", v.check_context(missing_date, matches, fetch)["issues"]["Sales|Manager"])


if __name__ == "__main__":
    unittest.main()
