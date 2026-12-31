"""Uji pembaca halaman (common/web_page.py) dan pengurai O*NET (stage3_enrichment/onet.py).

Data uji `tests/data/onet_11-2022_summary.html` adalah potongan halaman asli O*NET (CC BY 4.0, atribusi di berkas). Uji jaringan
nyata aktif bila AGENTIC_DS_NETWORK=1; tanpa itu dilewati."""
import io
import os
import tempfile
import unittest
import urllib.error
from pathlib import Path

from agentic_ds.common import web_page as wp
from agentic_ds.stages.stage3_enrichment import onet

FIXTURE = Path(__file__).resolve().parent / "data" / "onet_11-2022_summary.html"


class FakeResponse(io.BytesIO):
    def __init__(self, body: bytes, url: str, status: int = 200, charset="utf-8"):
        super().__init__(body)
        self.status, self._url = status, url
        self.headers = type("H", (), {"get_content_charset": lambda _self: charset})()

    def geturl(self):
        return self._url


class TestOnet(unittest.TestCase):
    def setUp(self):
        self.page = FIXTURE.read_text(encoding="utf-8")
        self.p = onet.parse_summary(self.page)

    def test_codes_and_urls(self):
        self.assertEqual(onet.normalize_code("11-2022"), "11-2022.00")
        self.assertEqual(onet.normalize_code(" 19-4021.00 "), "19-4021.00")
        self.assertEqual(onet.summary_url("41-4011"), "https://www.onetonline.org/link/summary/41-4011.00")
        for bad in ("112022", "11-202", "Sales Managers", "11-2022.0", ""):
            with self.subTest(bad), self.assertRaises(ValueError):
                onet.normalize_code(bad)

    def test_market_trend_mapping(self):
        cases = {"Much faster than average (7% or higher)": "rising", "Faster than average (5% to 6%)": "rising",
                 "Average (3% to 4%)": "stable", "Slower than average (1% to 2%)": "stable", "Little or no change": "stable",
                 "Decline (-1% or lower)": "declining", None: "unclear", "": "unclear", "Bright Outlook": "unclear",
                 "No Decline reported": "unclear"}                                  # kategori harus di awal teks, bukan di tengah
        for text, trend in cases.items():
            with self.subTest(text):
                self.assertEqual(onet.market_trend(text), trend)

    def test_parse_real_summary_page(self):
        p = self.p
        self.assertEqual((p["code"], p["title"]), ("11-2022.00", "Sales Managers"))
        self.assertEqual((len(p["tasks"]), len(p["knowledge"]), len(p["essential_skills"]), len(p["related_occupations"])), (19, 9, 9, 10))
        self.assertEqual(p["tasks"][0], "Oversee regional and local sales managers and their staffs.")
        self.assertEqual(p["knowledge"][0]["name"], "Sales and Marketing")
        self.assertTrue(p["knowledge"][0]["description"].startswith("Knowledge of principles and methods for showing"))
        self.assertEqual(p["essential_skills"][0], {"name": "Active Listening", "description": p["essential_skills"][0]["description"]})
        self.assertEqual([e["percent"] for e in p["education"]], [71, 19, 5])
        self.assertEqual(p["education"][0]["level"], "Bachelor’s degree required")
        self.assertEqual(p["job_zone"]["Title"], "Job Zone Four: Considerable Preparation Needed")
        self.assertIn("on-the-job training", p["job_zone"]["Job Training"])
        self.assertEqual((p["projected_growth"], p["projection_period"], p["market_trend"]), ("Faster than average (5% to 6%)", "2025-2035", "rising"))
        self.assertEqual(p["related_occupations"][0], {"code": "11-2011.00", "title": "Advertising and Promotions Managers"})
        self.assertEqual(p["missing"], [])

    def test_education_without_percentages(self):
        """Format kedua bagian Education (potongan halaman O*NET 19-4021.00, CC BY 4.0): daftar tanpa persentase responden."""
        section = ('<div id="Education" class="reportsection"><h2 class="report">Education</h2> <p>How much education does a new hire need to perform '
                   'a job in this occupation? Respondents said:</p> <ul class=""><li>Bachelor’s degree required for some jobs</li> '
                   '<li>High school diploma or equivalent required for some jobs</li> <li>Some college, no degree required for some jobs</li> </ul> </div>')
        p = onet.parse_summary(section)
        self.assertEqual([(e["percent"], e["level"]) for e in p["education"]],
                         [(None, "Bachelor’s degree required for some jobs"), (None, "High school diploma or equivalent required for some jobs"),
                          (None, "Some college, no degree required for some jobs")])
        self.assertIn("High school diploma or equivalent required for some jobs", onet.page_text(p).splitlines())
        self.assertNotIn("Education", p["missing"])
        self.assertEqual([e["percent"] for e in self.p["education"]], [71, 19, 5])                # format pertama tetap dipakai bila ada

    def test_missing_sections_are_reported_not_guessed(self):
        p = onet.parse_summary("<html><body><h1>x</h1></body></html>")
        self.assertEqual((p["code"], p["title"], p["tasks"], p["projected_growth"], p["market_trend"]), (None, None, [], None, "unclear"))
        self.assertEqual(p["missing"], list(onet.SECTIONS))

    def test_quotes_must_come_from_the_page(self):
        text = onet.page_text(self.p)
        self.assertTrue(onet.quote_in_page("resolve customer complaints regarding   sales", text))
        self.assertTrue(onet.quote_in_page("several years of work-related experience", text))
        self.assertFalse(onet.quote_in_page("strong leadership and vision skills", text))       # tidak ada di halaman
        self.assertFalse(onet.quote_in_page("Sales Managers", text))                             # kurang dari 3 kata
        self.assertFalse(onet.quote_in_page(None, text))
        for chrome in ("Select a State", "Show top 5", "displayed", "back to top"):                # tanpa tombol dan formulir
            self.assertNotIn(chrome, text)
        self.assertIn("Projected growth (2025-2035): Faster than average (5% to 6%)", text.splitlines())
        self.assertIn("Related occupation 11-2011.00: Advertising and Promotions Managers", text.splitlines())
        self.assertIn("71% responded: Bachelor’s degree required", text.splitlines())
        self.assertTrue(onet.quote_in_page("Knowledge of principles and methods for showing", text))
        self.assertFalse(onet.quote_in_page("and their staffs. Resolve customer complaints", text))                 # menyambung dua butir


class TestWebPage(unittest.TestCase):
    def test_domain_allowed(self):
        ok = ("onetonline.org",)
        self.assertTrue(wp.domain_allowed("https://www.onetonline.org/link/summary/11-2022.00", ok))
        self.assertTrue(wp.domain_allowed("https://onetonline.org/x", ok))
        for bad in ("http://www.onetonline.org/x", "https://evil-onetonline.org/x", "https://onetonline.org.evil.com/x", "https://bls.gov/x", "ftp://onetonline.org"):
            with self.subTest(bad):
                self.assertFalse(wp.domain_allowed(bad, ok))

    def test_fetch_caches_and_checks(self):
        url = onet.summary_url("11-2022")
        calls = []

        def opener(request, timeout):
            calls.append((request.full_url, request.get_header("User-agent"), timeout))
            return FakeResponse("halaman — isi".encode("utf-8"), url)
        with tempfile.TemporaryDirectory() as t:
            first = wp.fetch(url, onet.ALLOWED_DOMAINS, cache_dir=t, opener=opener)
            self.assertEqual((first["html"], first["from_cache"], first["final_url"]), ("halaman — isi", False, url))
            self.assertRegex(first["retrieved_date"], r"^\d{4}-\d{2}-\d{2}$")
            self.assertEqual(calls, [(url, wp.USER_AGENT, 30)])
            again = wp.fetch(url, onet.ALLOWED_DOMAINS, cache_dir=t, opener=opener)
            self.assertEqual((again["html"], again["from_cache"], again["retrieved_date"], len(calls)), ("halaman — isi", True, first["retrieved_date"], 1))
            self.assertEqual(len(list(Path(t).iterdir())), 1)
        self.assertFalse(wp.fetch(url, onet.ALLOWED_DOMAINS, opener=opener)["from_cache"])      # tanpa cache: diambil lagi
        self.assertEqual(len(calls), 2)

    def test_fetch_errors(self):
        url = onet.summary_url("11-2022")

        def raising(exc):
            def opener(request, timeout):
                raise exc
            return opener
        cases = [(raising(urllib.error.HTTPError(url, 403, "Forbidden", {}, None)), "HTTP 403"),
                 (raising(urllib.error.URLError("no route")), "unreachable: URLError"),
                 (raising(TimeoutError()), "unreachable: TimeoutError"),
                 (lambda r, t: FakeResponse(b"x", "https://evil.com/x"), "redirected outside"),
                 (lambda r, t: FakeResponse(b"x", url, status=500), "HTTP 500")]
        for opener, reason in cases:
            with self.subTest(reason), self.assertRaises(wp.PageError) as e:
                wp.fetch(url, onet.ALLOWED_DOMAINS, opener=opener)
            self.assertIn(reason, e.exception.reason)
        called = []
        with self.assertRaises(wp.PageError) as e:
            wp.fetch("https://www.bls.gov/ooh/x.htm", onet.ALLOWED_DOMAINS, opener=lambda r, t: called.append(1))
        self.assertIn("domain not allowed", e.exception.reason)
        self.assertEqual(called, [])                                                              # tidak ada permintaan jaringan

    def test_charset_from_headers(self):
        url = onet.summary_url("11-2022")
        page = wp.fetch(url, onet.ALLOWED_DOMAINS, opener=lambda r, t: FakeResponse("café".encode("latin-1"), url, charset="latin-1"))
        self.assertEqual(page["html"], "café")


@unittest.skipUnless(os.environ.get("AGENTIC_DS_NETWORK"), "set AGENTIC_DS_NETWORK=1 untuk uji jaringan nyata ke O*NET")
class TestLiveOnet(unittest.TestCase):
    def test_real_page_parses(self):
        p = onet.parse_summary(wp.fetch(onet.summary_url("11-2022"), onet.ALLOWED_DOMAINS)["html"])
        self.assertEqual((p["code"], p["title"], p["missing"]), ("11-2022.00", "Sales Managers", []))
        self.assertIn(p["market_trend"], ("rising", "stable", "declining", "unclear"))


if __name__ == "__main__":
    unittest.main()
