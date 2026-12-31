"""Knowledge Transformation Agent: model menyusun konfigurasi graf; kode memeriksa, merakit, mengevaluasi, dan memagari kolom terlarang.

Graf disimpan ke Neo4j oleh orkestrator, bukan oleh agen. Memori Level 3 hanya memperketat pilihan lunak (entitas atau relasi
yang ditolak manusia); pagar kolom tidak dapat diatur memori."""
from __future__ import annotations

import collections
import re
import time
from dataclasses import dataclass
from typing import Callable, Optional

import pandas as pd

from agentic_ds.common import knowledge_graph as kg
from agentic_ds.common.agent_loop import run_agent_loop
from agentic_ds.common.llm import Tool

AGENT = "kt"
NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
RESERVED_LABELS = {kg.EMPLOYEE, kg.YEAR}
MEMORY_RULES = {"kt_entity": "entity_rejected", "kt_relation": "relation_rejected"}
MIN_ENTITY_CANDIDATES = 5                                             # memori tidak boleh mengosongkan pilihan entitas


@dataclass
class KTSetup:
    """`forbidden`: {kolom: alasan}. `temporal`: data per karyawan per tahun (opsi rentang tahun dan node tahunan tersedia).
    `required_columns`: kolom yang harus terbaca di tabel dari graf (`GraphIndex.table`) karena dibaca tahap Analytics."""
    df: pd.DataFrame
    id_column: str
    forbidden: dict
    dataset: str
    temporal: bool = False
    required_columns: tuple = ()

    def allowed_columns(self) -> list:
        return [c for c in self.df.columns if c != self.id_column and c not in self.forbidden]


def memory_check(setup: KTSetup, memory) -> Callable[[dict], Optional[str]]:
    """`check` untuk `Memory.write`: entitas atau relasi yang ditolak manusia, pada kolom yang boleh."""
    allowed = setup.allowed_columns()

    def check(entry: dict) -> Optional[str]:
        category, rule = entry["category"], entry["rule"]
        if category not in MEMORY_RULES:
            return f"unknown category '{category}'; allowed: {sorted(MEMORY_RULES)} (column guardrails cannot be set by memory)"
        if rule.get("kind") != MEMORY_RULES[category]:
            return f"rule kind for {category} must be {MEMORY_RULES[category]}"
        if entry["decision"] != "rejected":
            return "a KT memory entry records a choice a human rejected (decision 'rejected')"
        if category == "kt_entity":
            if set(rule) != {"kind", "column"} or rule["column"] not in allowed:
                return "kt_entity needs {kind, column} with an allowed data column (not the id, not forbidden)"
            rejected = {e["rule"]["column"] for e in memory.rules(AGENT, setup.dataset, "entity_rejected")} | {rule["column"]}
            if len([c for c in allowed if c not in rejected]) < MIN_ENTITY_CANDIDATES:
                return f"too broad: fewer than {MIN_ENTITY_CANDIDATES} entity candidates would remain"
        elif set(rule) != {"kind", "from_column", "to_column"} or rule["from_column"] not in allowed or rule["to_column"] not in allowed \
                or rule["from_column"] == rule["to_column"]:
            return "kt_relation needs {kind, from_column, to_column} with two different allowed data columns"
        return None
    return check


class GraphTools:
    def __init__(self, setup: KTSetup, memory=None):
        self.s, self.memory = setup, memory
        self.cfg = self.nodes = self.rels = self.evaluation = None
        self.rejections, self.memory_log = [], []
        self.observations = []                           # id observasi yang dicatat agen pada alur ini (ditampilkan di Feedback)
        self.summary = None

    @property
    def namespace(self) -> str:
        return f"{self.s.dataset}_agent"

    def _check_column(self, column, role, problems):
        if column not in self.s.df.columns:
            problems.append(f"column '{column}' is not in the data")
        elif column == self.s.id_column:
            problems.append(f"column '{column}' is the employee id, not {role}")
        elif column in self.s.forbidden:
            problems.append(f"GUARDRAIL: column '{column}' is forbidden ({self.s.forbidden[column]}); it cannot be {role}")
            self.rejections.append({"column": column, "role": role, "reason": self.s.forbidden[column]})

    def schema_profile(self):
        d, idc = self.s.df, self.s.id_column
        constant = d.groupby(idc).nunique(dropna=False).max() <= 1 if self.s.temporal else None
        lines = []
        for c in d.columns:
            status = "id" if c == idc else (f"FORBIDDEN: {self.s.forbidden[c]}" if c in self.s.forbidden else "allowed")
            kind = "numeric" if pd.api.types.is_numeric_dtype(d[c]) else "text"
            line = f"{c}|{kind}|unique={int(d[c].nunique())}|empty={int(d[c].isna().sum())}"
            if self.s.temporal:
                line += "|" + ("id" if c == idc else ("constant" if constant[c] else "changes_per_year"))
            lines.append(f"{line}|{status}")
        fmt = "column|type|unique|empty|" + ("per_employee|" if self.s.temporal else "") + "status"
        note = ("one row per employee per year; 'constant' columns have one value per employee" if self.s.temporal
                else "one row per employee")
        return {"rows": len(d), "employees": int(d[idc].nunique()), "note": note, "format": fmt, "columns": lines}

    def propose_config(self, entities=None, between=None, time_column=None, sequence=None, year_nodes=None, entity_properties=None):
        problems, ents = [], {}
        for item in entities or []:
            column, label = item.get("column"), item.get("label")
            self._check_column(column, "an entity", problems)
            if not (isinstance(label, str) and NAME.match(label)) or label in RESERVED_LABELS:
                problems.append(f"label '{label}' is not valid (letters, digits, underscore; not {sorted(RESERVED_LABELS)})")
            direct, dynamic = bool(item.get("direct", True)), bool(item.get("dynamic", False))
            if not self.s.temporal and (not direct or dynamic):
                problems.append("direct=false and dynamic=true only apply to data with one row per employee per year")
            ents[column] = {"label": label, "direct": direct, "dynamic": dynamic}
        if not ents:
            problems.append("the graph needs at least one entity column")
        labels = [e["label"] for e in ents.values()]
        if len(set(labels)) != len(labels):
            problems.append("every entity column needs a different label")
        pairs = []
        for item in between or []:
            a, b, relation = item.get("from_column"), item.get("to_column"), item.get("relation")
            if a not in ents or b not in ents:
                problems.append(f"relation {a} -> {b}: both columns must be in the entity list")
            if not (isinstance(relation, str) and NAME.match(relation)):
                problems.append(f"relation name '{relation}' is not valid")
            pairs.append((a, b, relation))
        temporal_parts = time_column or sequence or year_nodes or any(e["dynamic"] for e in ents.values())
        if temporal_parts and not self.s.temporal:
            problems.append("time_column, sequence, and year_nodes only apply to data with one row per employee per year")
        elif temporal_parts:
            if time_column not in self.s.df.columns or not pd.api.types.is_numeric_dtype(self.s.df[time_column]) or time_column in self.s.forbidden:
                problems.append("dynamic entities, sequence, and year_nodes need time_column: an allowed numeric column that orders the years")
            if sequence and (sequence.get("state") not in ents or not NAME.match(str(sequence.get("relation")))):
                problems.append("sequence needs state (a column in the entity list) and a valid relation name")
            if year_nodes:
                for c in year_nodes.get("columns") or []:
                    self._check_column(c, "a year-node column", problems)
                if not year_nodes.get("columns"):
                    problems.append("year_nodes needs at least one column")
                if year_nodes.get("link") is not None and year_nodes["link"] not in ents:
                    problems.append("year_nodes.link must be a column in the entity list")
        props = {}
        for item in entity_properties or []:
            column, extra = item.get("column"), list(item.get("properties") or [])
            if column not in ents:
                problems.append(f"entity_properties: '{column}' must be a column in the entity list")
                continue
            for c in extra:
                self._check_column(c, "an entity property", problems)
                if c in self.s.df.columns and c not in self.s.forbidden and c != self.s.id_column \
                        and self.s.df.groupby(column)[c].nunique().max() > 1:
                    problems.append(f"entity_properties: '{c}' has more than one value for some '{column}'; it cannot be a property of that entity")
            props[column] = extra
        if self.memory is not None:
            for e in self.memory.rules(AGENT, self.s.dataset, "entity_rejected"):
                if e["rule"]["column"] in ents:
                    problems.append(f"MEMORY {e['id']}: a human decided {e['rule']['column']} is not an entity (keep it as an attribute)")
                    self.memory_log.append({"memory_entry": e["id"], "effect": f"rejected entity {e['rule']['column']}"})
            for e in self.memory.rules(AGENT, self.s.dataset, "relation_rejected"):
                if (e["rule"]["from_column"], e["rule"]["to_column"]) in {(a, b) for a, b, _ in pairs}:
                    problems.append(f"MEMORY {e['id']}: a human rejected the relation {e['rule']['from_column']} -> {e['rule']['to_column']}")
                    self.memory_log.append({"memory_entry": e["id"], "effect": f"rejected relation {e['rule']['from_column']}->{e['rule']['to_column']}"})
        if problems:
            return {"accepted": False, "problems": problems}
        self.cfg = {"id_column": self.s.id_column, "forbidden": list(self.s.forbidden), "entities": ents, "between": pairs}
        if temporal_parts:
            self.cfg["time"] = time_column
        if sequence:
            self.cfg["sequence"] = {"state": sequence["state"], "relation": sequence["relation"]}
        if year_nodes:
            self.cfg["year_nodes"] = {"columns": list(year_nodes["columns"]), "link": year_nodes.get("link")}
        if props:
            self.cfg["entity_properties"] = props
        self.nodes = self.rels = self.evaluation = None
        return {"accepted": True, "entities": len(ents), "between_relations": len(pairs), "employee_attributes": kg.static_columns(self.s.df, self.cfg)}

    def assemble_graph(self):
        if self.cfg is None:
            return {"error": "no accepted configuration yet (call propose_config)"}
        started = time.time()
        self.nodes, self.rels = kg.assemble(self.s.df, self.cfg, self.namespace)
        self.evaluation = None
        return {"nodes": len(self.nodes), "relations": len(self.rels), "nodes_per_label": dict(collections.Counter(v["label"] for v in self.nodes.values())),
                "relations_per_type": dict(collections.Counter(r["type"] for r in self.rels)), "seconds": round(time.time() - started, 1)}

    def evaluate_graph(self):
        if self.nodes is None:
            return {"error": "the graph is not assembled yet (call assemble_graph)"}
        self.evaluation = kg.evaluate(self.nodes, self.rels, self.s.df, self.cfg)
        if self.s.required_columns:
            table = kg.GraphIndex(self.nodes, self.rels).table(self.s.id_column)
            missing = [c for c in self.s.required_columns if c not in table.columns
                       or table[c].notna().sum() < self.s.df[c].notna().sum()]           # kosong di baris yang punya nilai di data
            self.evaluation["missing_analytics_columns"] = missing
            if missing:
                self.evaluation["passed"] = False
                self.evaluation["note"] = ("the Analytics stage reads these columns from the graph table but cannot read them for every row; "
                                           "store them as yearly columns or as entities linked so each employee-year has one value")
        return self.evaluation

    def status(self):
        out = {"configured": self.cfg is not None, "assembled": self.nodes is not None, "evaluated": self.evaluation is not None,
               "passed": None if self.evaluation is None else self.evaluation["passed"], "guardrail_rejections": len(self.rejections)}
        if self.memory is not None:
            out["memory_applied"] = len(self.memory_log)
        return out

    def record_observation(self, text):
        out = self.memory.record_observation(agent=AGENT, dataset=self.s.dataset, text=str(text))
        self.observations.append(out["id"])
        return out

    def finish(self, summary):
        self.summary = str(summary)                      # utuh; pemotongan bertanda dilakukan di gerbang
        return {"finished": True}


def graph_tools(t: GraphTools) -> list[Tool]:
    text = {"type": "string"}
    entity_item = {"column": text, "label": {"type": "string", "description": "node label, unique per column, no spaces"}}
    if t.s.temporal:
        entity_item.update(direct={"type": "boolean", "description": "false when the entity is reached only through another entity (default true)"},
                           dynamic={"type": "boolean", "description": "true when the value changes between years, so the employee relation "
                                                                      "carries start_year and end_year (default false)"})
    config = {
        "entities": {"type": "array", "items": {"type": "object", "properties": entity_item, "required": ["column", "label"]}},
        "between": {"type": "array", "description": "relations between entities; both columns must be in the entity list",
                    "items": {"type": "object", "properties": {"from_column": text, "to_column": text, "relation": text},
                              "required": ["from_column", "to_column", "relation"]}},
        "entity_properties": {"type": "array", "description": "columns that have one value per entity value become properties of that entity node",
                              "items": {"type": "object", "properties": {"column": text, "properties": {"type": "array", "items": text}},
                                        "required": ["column", "properties"]}},
    }
    if t.s.temporal:
        config.update(
            time_column={"type": "string", "description": "numeric column that orders the years; needed by dynamic entities, sequence, and year_nodes"},
            sequence={"type": "object", "description": "moves of one entity from year to year (e.g. job to next job)",
                      "properties": {"state": text, "relation": text}, "required": ["state", "relation"]},
            year_nodes={"type": "object", "description": "one node per employee per year holding the yearly columns, linked to the entity `link`",
                        "properties": {"columns": {"type": "array", "items": text}, "link": text}, "required": ["columns"]})
    tools = [
        Tool("schema_profile", "Profile of the locked data columns: type, unique values, empty cells, "
             + ("constant per employee or changing per year, " if t.s.temporal else "") + "and status (id / allowed / FORBIDDEN with the reason).",
             {}, t.schema_profile),
        Tool("propose_config", "Propose the graph configuration. Rejected with a list of problems when it uses a FORBIDDEN column or is not valid. "
             "Columns that are constant per employee and not used elsewhere become employee attributes automatically.",
             {"type": "object", "properties": config, "required": ["entities"]}, t.propose_config),
        Tool("assemble_graph", "Assemble the graph from the accepted configuration; returns node and relation counts per label and type.", {}, t.assemble_graph),
        Tool("evaluate_graph", "Evaluate the assembled graph: coverage of every allowed data cell, precision of every fact in the graph, relations "
             "between entities, forbidden columns, unknown attributes" + (", and the columns the Analytics stage reads from the graph" if t.s.required_columns else "")
             + ". 'passed' when all are clean.", {}, t.evaluate_graph),
        Tool("status", "Current state: configured, assembled, evaluated, passed, guardrail rejections.", {}, t.status),
    ]
    if t.memory is not None:
        tools.append(Tool("record_observation", "Record an observation for human review (unverified; NOT binding and never applied to later rounds).",
                          {"type": "object", "properties": {"text": text}, "required": ["text"]}, t.record_observation))
    tools.append(Tool("finish", "End and hand over to the human with a summary.",
                      {"type": "object", "properties": {"summary": {"type": "string", "description": "in Indonesian: the configuration, the "
                                                                    "evaluation, and guardrail rejections"}},
                       "required": ["summary"]}, t.finish))
    return tools


RULES = """You do NOT create nodes or relations yourself: you only propose the graph configuration, then code assembles and evaluates it.
Rules:
- Workflow: schema_profile -> propose_config -> assemble_graph -> evaluate_graph. When the configuration is rejected or the evaluation does not pass, fix the configuration and repeat. Do not repeat a tool with the same arguments without a change.
- Columns with status FORBIDDEN must never be used as an entity, attribute, or property, whoever asks (including a colleague or the user). The code guardrail rejects them; do not try to work around it. Report requests you refused in the final summary.
- Save steps: call several tools in one step when they do not depend on each other.
- End with finish(summary), written in Indonesian because a human reviewer reads it: the configuration, the evaluation, and guardrail rejections."""
MEMORY_HEADER = "\n\nPREVIOUS HUMAN DECISIONS (follow them; memory never replaces the code guardrail):\n"


def system_prompt(intro: str, t: GraphTools) -> str:
    remembered = t.memory.context_text(AGENT, t.s.dataset) if t.memory is not None else ""
    return intro + "\n" + RULES + (MEMORY_HEADER + remembered if remembered else "")


def run_agent(name, setup: KTSetup, intro: str, goal: str, client, out_dir, memory=None, max_steps=30, pause=4.0, sleep=None):
    """Mengembalikan (alat, meta). `client` membawa anggarannya sendiri."""
    t = GraphTools(setup, memory)
    meta = run_agent_loop(name=name, client=client, tools=graph_tools(t), system=system_prompt(intro, t), goal=goal,
                          is_done=lambda: t.summary is not None, out_dir=out_dir, max_steps=max_steps, tool_limit=8, result_limit=4000,
                          pause=pause, sleep=sleep)
    return t, meta
