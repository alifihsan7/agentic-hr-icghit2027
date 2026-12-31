"""Uji common/llm.py tanpa API."""
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from agentic_ds.common import llm
from agentic_ds.common.llm import Budget, BudgetExceeded, QuotaExceeded, Response, ServiceUnavailable, Tool
from tests.fake_llm import FakeProvider


class Error429(Exception):
    code = 429


class Error400(Exception):
    code = 400


class Error503(Exception):
    code = 503


class TestProvider(unittest.TestCase):
    def setUp(self):
        self.trace = Path(tempfile.mkdtemp()) / "trace.jsonl"
        self.sleeps = []

    def client(self, script, **kw):
        return FakeProvider(script, trace=self.trace, sleep=self.sleeps.append, **kw)

    def rows(self):
        return [json.loads(x) for x in self.trace.read_text(encoding="utf-8").splitlines()]

    def test_success_is_traced_without_secrets(self):
        r = self.client([Response(text="ok", input_tokens=10, output_tokens=2)]).generate("halo", label="uji")
        self.assertEqual(r.text, "ok")
        rows = self.rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]["status"], rows[0]["total_tokens"], rows[0]["label"]), ("ok", 12, "uji"))
        self.assertNotIn("api", json.dumps(rows[0]).lower())

    def test_backs_off_on_429_then_succeeds(self):
        self.assertEqual(self.client([Error429("rate limited"), Error429("slow down"), Response(text="ok")]).generate("x").text, "ok")
        self.assertEqual(len(self.sleeps), 2)

    def test_delay_follows_provider_reset_hint(self):
        self.assertEqual(self.client([Exception("503 HTTP 403 (reset after 1m 46s)"), Response(text="ok")]).generate("x").text, "ok")
        self.assertEqual(self.sleeps, [108.0])
        self.assertIsNone(llm._delay_from_error(Exception("503 no hint")))
        self.assertEqual(llm._delay_from_error(Exception("reset after 45s")), 47.0)
        self.assertEqual(llm._delay_from_error(Exception("reset after 20m 0s")), 180.0)

    def test_quota_exceeded_after_all_attempts(self):
        c = self.client([Error429("429")] * 4, max_attempts=4)
        with self.assertRaises(QuotaExceeded):
            c.generate("x")
        self.assertEqual(self.rows()[-1]["status"], "failed")
        self.assertEqual(len(self.sleeps), 3)
        self.assertEqual(c.budget.calls, 1)                  # panggilan gagal tetap dihitung

    def test_capacity_503_is_service_unavailable_not_quota(self):
        capacity = "Error code: 503 - No capacity available for model gemini-3.8-flash-medium on the server"
        c = self.client([Error503(capacity)] * 4, max_attempts=4)
        with self.assertRaisesRegex(ServiceUnavailable, "service unavailable after 4 attempts"):
            c.generate("x")
        self.assertEqual(len(self.sleeps), 3)                # tetap dicoba ulang
        exhausted = Exception("quota")
        exhausted.status = "RESOURCE_EXHAUSTED"
        for quota in (Error429("rate limited"), Exception("503 HTTP 403 (reset after 1m 46s)"), Exception("RESOURCE_EXHAUSTED"), exhausted,
                      Exception("Error code: 429 - too many requests")):
            with self.subTest(str(quota)), self.assertRaises(QuotaExceeded):
                self.client([quota], max_attempts=1).generate("x")

    def test_timeout_and_connection_errors_are_retried(self):
        class APITimeoutError(Exception):                       # nama kelas openai; pesannya tanpa kode HTTP
            pass

        class APIConnectionError(Exception):
            pass
        for error in (APITimeoutError("Request timed out."), APIConnectionError("Connection error."), TimeoutError("read"), ConnectionResetError("reset")):
            with self.subTest(type(error).__name__):
                self.sleeps.clear()
                self.assertEqual(self.client([error, Response(text="ok")]).generate("x").text, "ok")
                self.assertEqual(len(self.sleeps), 1)
        with self.assertRaisesRegex(ServiceUnavailable, "service unavailable after 2 attempts"):
            self.client([APITimeoutError("Request timed out.")] * 2, max_attempts=2).generate("x")

    def test_access_denied_is_not_retried(self):
        disabled = Error503("Error code: 503 - {'error': {'message': '[antigravity/gemini-3.8-flash] [403]: This service has been disabled "
                            "in this account for violation of Terms of Service.'}}")
        class Error401(Exception):
            code = 401
        for error in (disabled, Error401("Unauthorized"), Error400("Incorrect API key provided"), Exception("invalid_api_key"),
                      Exception("Your account has been suspended"), Exception("violation of the terms"),
                      Exception("This service has been disabled in this account")):
            with self.subTest(str(error)):
                self.sleeps.clear()
                c = self.client([error, Response(text="unreached")])
                with self.assertRaisesRegex(llm.AccessDenied, "not retried"):
                    c.generate("x")
                self.assertEqual((self.sleeps, c.budget.calls), ([], 1))
        with self.assertRaises(QuotaExceeded):                 # 403 berpetunjuk pulih tetap kuota sementara
            self.client([Exception("503 HTTP 403 has been disabled (reset after 1m 46s)")], max_attempts=1).generate("x")

    def test_non_transient_error_is_not_retried(self):
        c = self.client([Error400("bad input"), Response(text="unreached")])
        with self.assertRaises(Error400):
            c.generate("x")
        self.assertEqual(self.sleeps, [])

    def test_call_budget(self):
        c = self.client([Response(text="a"), Response(text="b"), Response(text="c")], budget=Budget(max_calls=2))
        c.generate("1"); c.generate("2")
        with self.assertRaises(BudgetExceeded):
            c.generate("3")
        self.assertEqual(len(c.prompts), 2)

    def test_token_budget_checked_before_each_call(self):
        c = self.client([Response(text="a", input_tokens=60, output_tokens=50), Response(text="b")], budget=Budget(max_tokens=100))
        c.generate("1")                                      # 0 < 100: berjalan walau hasilnya melewati batas
        with self.assertRaises(BudgetExceeded):
            c.generate("2")

    def test_run_tools_reports_errors_instead_of_raising(self):
        tools = [Tool("add", "sum", {}, lambda a, b: a + b), Tool("broken", "fails", {}, lambda: 1 / 0)]
        r = Response(tool_calls=[{"name": "add", "args": {"a": 2, "b": 3}}, {"name": "broken", "args": {}}, {"name": "missing", "args": {}}])
        out = self.client([]).run_tools(r, tools)
        self.assertEqual(out[0]["result"], 5)
        self.assertIn("ZeroDivisionError", out[1]["error"])
        self.assertIn("unknown tool", out[2]["error"])


class TestSettings(unittest.TestCase):
    def env(self, **values):
        return mock.patch.object(llm, "find_setting", lambda name: values.get(name))

    def test_settings_come_from_llm_names_only(self):
        with self.env(LLM_BASE_URL="http://x/v1", LLM_MODEL="m"):
            self.assertEqual(llm.model_settings(), ("http://x/v1", "m"))
            self.assertEqual(llm.model_settings("arg"), ("http://x/v1", "arg"))
        with self.env(LLM_BASE_URL="http://x/v1"):
            self.assertEqual(llm.model_settings("arg"), ("http://x/v1", "arg"))
        for values, missing in (({"LLM_MODEL": "m"}, "LLM_BASE_URL"), ({"LLM_BASE_URL": "http://x/v1"}, "LLM_MODEL"),
                                ({"NINE_ROUTER_BASE_URL": "http://x/v1", "NINE_ROUTER_MODEL": "m"}, "LLM_BASE_URL, LLM_MODEL")):
            with self.env(**values), self.assertRaises(RuntimeError) as c:
                llm.model_settings()
            self.assertIn(missing, str(c.exception))

    def test_openai_compatible_reads_llm_settings(self):
        used = {}

        class FakeOpenAI:
            def __init__(self, base_url, api_key, **kw):
                used.update(base_url=base_url, api_key=api_key)
        module = types.ModuleType("openai"); module.OpenAI = FakeOpenAI
        with mock.patch.dict(sys.modules, {"openai": module}):
            with self.env(LLM_MODEL="m", LLM_BASE_URL="http://x/v1", LLM_API_KEY="k", NINE_ROUTER_API_KEY="old"):
                self.assertEqual(llm.OpenAICompatible().model, "m")
            self.assertEqual(used, {"base_url": "http://x/v1", "api_key": "k"})
            with self.env(LLM_MODEL="m", LLM_BASE_URL="http://x/v1", LLM_API_KEY="k"):
                c = llm.OpenAICompatible(model="arg", base_url="http://arg/v1", api_key="argkey")
            self.assertEqual((c.model, used), ("arg", {"base_url": "http://arg/v1", "api_key": "argkey"}))
            with self.env(LLM_MODEL="m", LLM_BASE_URL="http://x/v1"):
                llm.OpenAICompatible()
            self.assertEqual(used["api_key"], "no-key")
            for values in ({}, {"LLM_MODEL": "m"}, {"LLM_BASE_URL": "http://x/v1"}):
                with self.env(**values), self.assertRaises(RuntimeError):
                    llm.OpenAICompatible()

    def test_real_client_factory_passes_endpoint_limits_and_trace(self):
        from agentic_ds.orchestrator import agents
        used = {}

        class FakeOpenAI:
            def __init__(self, base_url, api_key, **kw):
                used.update(base_url=base_url)
        module = types.ModuleType("openai"); module.OpenAI = FakeOpenAI
        with mock.patch.dict(sys.modules, {"openai": module}), self.env(LLM_MODEL="env", LLM_BASE_URL="http://env/v1"), \
                tempfile.TemporaryDirectory() as t:
            c = agents.real_client_factory("http://f/v1", "m")("enrichment", Path(t) / "trace", {"max_calls": 3, "max_tokens": 900})
            self.assertEqual((used["base_url"], c.model, c.budget.max_calls, c.budget.max_tokens), ("http://f/v1", "m", 3, 900))
            self.assertEqual(c.trace, Path(t) / "trace" / "trace_llm_enrichment.jsonl")

    def test_openai_compatible_builds_request_and_parses_tool_calls(self):
        sent = {}
        call = types.SimpleNamespace(function=types.SimpleNamespace(name="add", arguments='{"a": 1}'))
        bad = types.SimpleNamespace(function=types.SimpleNamespace(name="add", arguments="{rusak"))
        reply = types.SimpleNamespace(choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=None, tool_calls=[call, bad]))],
                                      usage=types.SimpleNamespace(prompt_tokens=7, completion_tokens=3))

        class FakeOpenAI:
            def __init__(self, **kw):
                self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=lambda **k: sent.update(k) or reply))
        module = types.ModuleType("openai"); module.OpenAI = FakeOpenAI
        with mock.patch.dict(sys.modules, {"openai": module}), self.env(LLM_MODEL="m", LLM_BASE_URL="http://x/v1"):
            c = llm.OpenAICompatible()
            r = c.generate("p", system="s", json_schema={"type": "object"}, tools=[Tool("add", "d", {}, lambda a: a)])
        self.assertEqual(r.tool_calls, [{"name": "add", "args": {"a": 1}}, {"name": "add", "args": {}}])
        self.assertEqual((r.input_tokens, r.output_tokens, r.text), (7, 3, ""))
        self.assertEqual(sent["messages"][0]["role"], "system")
        self.assertIn("Reply ONLY with valid JSON", sent["messages"][0]["content"])
        self.assertEqual(sent["response_format"], {"type": "json_object"})
        self.assertEqual(sent["tools"][0]["function"]["parameters"], {"type": "object", "properties": {}})


if __name__ == "__main__":
    unittest.main()
