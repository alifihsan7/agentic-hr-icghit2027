"""Pencatat temuan Validation Agent: temuan hanya dapat dicatat lewat `ref` dari hasil alat, jadi model tidak bisa mengarang id."""
from __future__ import annotations

from typing import Optional

from agentic_ds.common.llm import Tool
from agentic_ds.common.text import truncate_marked

SEVERITIES = ("high", "medium", "low")
EVIDENCE_LIMIT = 300


class FindingRecorder:
    def __init__(self, categories):
        self.categories = list(categories)
        self.refs, self.findings, self.summary = {}, [], None

    def store(self, ids) -> Optional[str]:
        """Menyimpan id unik terurut dan mengembalikan `ref`-nya; None bila tidak ada id."""
        ids = sorted({int(i) for i in ids})
        if not ids:
            return None
        ref = f"h{len(self.refs) + 1}"
        self.refs[ref] = ids
        return ref

    def record_finding(self, category, column, ref, severity, evidence):
        if category not in self.categories:
            return {"error": f"category must be one of {self.categories}"}
        if ref not in self.refs:
            return {"error": f"unknown ref '{ref}'; use a ref from a tool result"}
        if severity not in SEVERITIES:
            return {"error": f"severity must be one of {list(SEVERITIES)}"}
        self.findings.append({"category": category, "column": column, "ids": self.refs[ref], "severity": severity,
                              "evidence": truncate_marked(evidence, EVIDENCE_LIMIT)})
        return {"recorded": True, "findings": len(self.findings), "ids": len(self.refs[ref])}

    def finish(self, summary):
        self.summary = str(summary)                      # utuh; pemotongan bertanda dilakukan di gerbang
        return {"finished": True}

    def recorder_tools(self) -> list[Tool]:
        text = {"type": "string"}
        return [
            Tool("record_finding", "Record a finding. `ref` must come from a tool result (ids cannot be typed in).",
                 {"type": "object", "properties": {
                     "category": {"type": "string", "description": " | ".join(self.categories)}, "column": text, "ref": text,
                     "severity": {"type": "string", "enum": list(SEVERITIES)},
                     "evidence": {"type": "string", "description": "short evidence from the tool result, written in Indonesian"}},
                  "required": ["category", "column", "ref", "severity", "evidence"]}, self.record_finding),
            Tool("finish", "End the check and hand over to human review.",
                 {"type": "object", "properties": {"summary": {"type": "string", "description": "in Indonesian: what was checked, the findings, "
                                                               "and whether the data is ready to be locked"}},
                  "required": ["summary"]}, self.finish),
        ]
