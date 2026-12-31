"""Model tiruan untuk uji tanpa API."""
from __future__ import annotations

from agentic_ds.common.llm import Provider, Response


class FakeProvider(Provider):
    """`script` berisi Response atau Exception yang dikembalikan berurutan."""
    name = "fake"

    def __init__(self, script: list, **kw):
        super().__init__("fake", **kw)
        self.script = list(script)
        self.prompts = []
        self.systems = []

    def _call(self, prompt, system, json_schema, temperature, tools) -> Response:
        self.prompts.append(prompt)
        self.systems.append(system)
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step
