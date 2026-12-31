"""Uji loop agen bersama (common/agent_loop.py) dengan klien palsu."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from agentic_ds.common.agent_loop import run_agent_loop, tolerant
from agentic_ds.common.llm import Budget, Response, ServiceUnavailable, Tool
from tests.fake_llm import FakeProvider


def call(name, **args):
    return {"name": name, "args": args}


class Toolbox:
    def __init__(self):
        self.done = False
        self.seen = []

    def tools(self):
        def look(item: str):
            self.seen.append(item)
            return {"item": item, "value": len(item)}

        def big():
            return {"text": "x" * 500}

        def finish(summary: str):
            self.done = True
            return {"finished": True}
        return [Tool("look", "d", {}, look), Tool("big", "d", {}, big), Tool("finish", "d", {}, finish)]


class TestRunAgentLoop(unittest.TestCase):
    def setUp(self):
        self.out = Path(tempfile.mkdtemp())
        self.box = Toolbox()

    def run_loop(self, script, **kw):
        client = FakeProvider(script, budget=kw.pop("budget", None))
        meta = run_agent_loop(name="test", client=client, tools=self.box.tools(), system="SYS", goal="find things",
                              is_done=lambda: self.box.done, out_dir=self.out, **kw)
        return client, meta

    def trace(self):
        return [json.loads(x) for x in (self.out / "trace_agent_test.jsonl").read_text(encoding="utf-8").splitlines()]

    def test_finishes_and_feeds_results_back(self):
        client, meta = self.run_loop([Response(tool_calls=[call("look", item="abc")]),
                                      Response(tool_calls=[call("finish", summary="ok")])])
        self.assertEqual((meta["status"], meta["steps"], meta["calls"]), ("finished", 2, 2))
        self.assertIn("GOAL:\nfind things", client.prompts[0])
        self.assertIn("(none yet)", client.prompts[0])
        self.assertIn('look({"item": "abc"}) -> {"item": "abc", "value": 3}', client.prompts[1])
        self.assertIn("Steps left: 29", client.prompts[1])
        self.assertEqual(client.systems, ["SYS", "SYS"])
        self.assertEqual([r["tool"] for r in self.trace()], ["look", "finish"])

    def test_unknown_argument_dropped_and_reported(self):
        client, _ = self.run_loop([Response(tool_calls=[call("look", item="a", reason="why")]),
                                   Response(tool_calls=[call("finish", summary="ok")])])
        self.assertEqual(self.box.seen, ["a"])
        self.assertIn('"ignored_args": ["reason"]', client.prompts[1])

    def test_tool_error_goes_back_to_model(self):
        client, meta = self.run_loop([Response(tool_calls=[call("look"), call("nope")]),
                                      Response(tool_calls=[call("finish", summary="ok")])])
        self.assertIn("TypeError", client.prompts[1])
        self.assertIn("unknown tool: nope", client.prompts[1])
        self.assertEqual(meta["status"], "finished")

    def test_calls_over_limit_are_not_run_and_model_is_told(self):
        client, _ = self.run_loop([Response(tool_calls=[call("look", item=str(i)) for i in range(4)]),
                                   Response(tool_calls=[call("finish", summary="ok")])], tool_limit=3)
        self.assertEqual(self.box.seen, ["0", "1", "2"])
        self.assertIn("WARNING: 1 tool calls were NOT run (limit 3 per step): look", client.prompts[1])

    def test_finish_beyond_limit_does_not_end_the_run(self):
        _, meta = self.run_loop([Response(tool_calls=[call("look", item="a"), call("finish", summary="ok")]),
                                 Response(tool_calls=[call("finish", summary="ok")])], tool_limit=1)
        self.assertEqual((meta["status"], meta["steps"]), ("finished", 2))

    def test_two_silent_steps_in_a_row_stop(self):
        _, meta = self.run_loop([Response(text="thinking"), Response(text="still")])
        self.assertEqual((meta["status"], meta["steps"]), ("stopped: no tool call", 2))

    def test_silent_count_resets_after_a_tool_call(self):
        client, meta = self.run_loop([Response(text="hmm"), Response(tool_calls=[call("look", item="a")]), Response(text="hmm"),
                                      Response(tool_calls=[call("finish", summary="ok")])])
        self.assertEqual(meta["status"], "finished")
        self.assertIn("(no tool called) hmm", client.prompts[1])

    def test_budget_stops_the_run(self):
        _, meta = self.run_loop([Response(tool_calls=[call("look", item="a")])] * 3, budget=Budget(max_calls=2))
        self.assertEqual((meta["status"], meta["steps"], meta["calls"]), ("stopped: BudgetExceeded", 3, 2))

    def test_service_unavailable_stops_the_run(self):
        class Down(FakeProvider):
            def generate(self, *a, **k):
                raise ServiceUnavailable("503")
        meta = run_agent_loop(name="test", client=Down([]), tools=self.box.tools(), system="SYS", goal="g", is_done=lambda: False, out_dir=self.out)
        self.assertEqual((meta["status"], meta["steps"]), ("stopped: ServiceUnavailable", 1))

    def test_access_denied_stops_the_run(self):
        from agentic_ds.common.llm import AccessDenied
        from agentic_ds.orchestrator.agents import agent_failed

        class Denied(FakeProvider):
            def generate(self, *a, **k):
                raise AccessDenied("disabled")
        meta = run_agent_loop(name="test", client=Denied([]), tools=self.box.tools(), system="SYS", goal="g", is_done=lambda: False, out_dir=self.out)
        self.assertEqual((meta["status"], meta["steps"]), ("stopped: AccessDenied", 1))
        self.assertTrue(agent_failed({"status": meta["status"]}))                  # orkestrator menghentikan alur

    def test_step_limit(self):
        _, meta = self.run_loop([Response(tool_calls=[call("look", item="a")])] * 3, max_steps=3)
        self.assertEqual((meta["status"], meta["steps"]), ("step_limit", 3))

    def test_long_result_is_truncated_with_marker(self):
        client, _ = self.run_loop([Response(tool_calls=[call("big")]), Response(tool_calls=[call("finish", summary="ok")])], result_limit=50)
        self.assertIn("[TRUNCATED: 512 characters in full]", client.prompts[1])
        self.assertNotIn("x" * 60, client.prompts[1])

    def test_history_window_keeps_latest_lines(self):
        client, _ = self.run_loop([Response(tool_calls=[call("look", item="a")]), Response(tool_calls=[call("look", item="b")]),
                                   Response(tool_calls=[call("finish", summary="ok")])], history_window=1)
        self.assertNotIn('"item": "a"', client.prompts[2])
        self.assertIn('"item": "b"', client.prompts[2])

    def test_pause_before_each_step(self):
        sleeps = []
        self.run_loop([Response(tool_calls=[call("look", item="a")]), Response(tool_calls=[call("finish", summary="ok")])],
                      pause=4, sleep=sleeps.append)
        self.assertEqual(sleeps, [4, 4])
        with mock.patch("agentic_ds.common.agent_loop.time.sleep") as default_sleep:
            self.run_loop([Response(tool_calls=[call("finish", summary="ok")])], pause=2, sleep=None)
        default_sleep.assert_called_once_with(2)

    def test_old_trace_is_replaced(self):
        (self.out / "trace_agent_test.jsonl").write_text('{"old": true}\n', encoding="utf-8")
        self.run_loop([Response(tool_calls=[call("finish", summary="ok")])])
        self.assertEqual(len(self.trace()), 1)


class TestTolerant(unittest.TestCase):
    def test_required_argument_still_enforced(self):
        f = tolerant(lambda a: {"a": a})
        self.assertEqual(f(a=1), {"a": 1})
        self.assertEqual(f(a=1, b=2), {"a": 1, "ignored_args": ["b"]})
        with self.assertRaises(TypeError):
            f(b=2)

    def test_non_dict_result_and_kwargs_function_untouched(self):
        self.assertEqual(tolerant(lambda a: a)(a=1, b=2), 1)
        g = lambda **kw: kw
        self.assertIs(tolerant(g), g)


if __name__ == "__main__":
    unittest.main()
