"""Tahap 6, fase Development, loop tingkat posisi (loop per karyawan di `development_programs.py`). Tanpa label dan tanpa model prediksi.

Prioritas tinggi = `training_gap` > 0 dan stagnan; sedang = salah satu. Stagnan = `YearsSinceLastPromotion` >= 3 atau
`YearsInCurrentRole` >= 7 (kuartil atas data). Pemeriksa menolak angka di luar bukti, klaim sebab, janji promosi, dan penyebutan
minat karyawan (tidak ada datanya)."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd

from agentic_ds.common import knowledge_graph as kg
from agentic_ds.common import recommendation_checks as rc
from agentic_ds.common.agent_loop import run_agent_loop
from agentic_ds.common.llm import Tool
from agentic_ds.common.memory import normalize, phrase_is_specific
from agentic_ds.stages.stage3_enrichment import enrichment
from agentic_ds.stages.stage5_knowledge_transformation import graph as graph_stage

ID, POSITION = enrichment.ID, graph_stage.POSITION
AGENT, ANALYSIS = "analytics", "development"
STAGNATION = {"YearsSinceLastPromotion": 3, "YearsInCurrentRole": 7}
MIN_POSITION, PRIORITY_LIST_LIMIT = 5, 10
HIGH, MEDIUM, LOW = "high", "medium", "low"
NUMERIC = ["TrainingTimesLastYear", "training_gap", "YearsSinceLastPromotion", "YearsInCurrentRole", "YearsAtCompany", "YearsWithCurrManager",
           "JobLevel", "career_velocity", "TotalWorkingYears"]
CONTEXT = ["occupation_code", "occupation_title", "market_trend", "projected_growth", "key_competencies", "typical_next_roles",
           "training_types", "typical_education", "context_source"]
EVIDENCE_COLUMNS = [*NUMERIC, "Education", "EducationField", "PerformanceRating", "job_level_ladder", "next_levels", *CONTEXT]
REQUIRED = [POSITION, "Department", "JobRole", *NUMERIC, "Education", "EducationField", "PerformanceRating"]
MEMORY_KINDS = {"stagnation_threshold": ("development_stagnation", "accepted"), "position_minimum": ("development_recommendation", "accepted"),
                "program_excluded": ("development_program", "rejected"), "forbidden_phrase": ("development_recommendation", "rejected")}
STAGNATION_RANGE = {"YearsSinceLastPromotion": (1, 10), "YearsInCurrentRole": (2, 15)}
POSITION_MINIMUM_RANGE = (MIN_POSITION, 30)
MEMORY_HEADER = "\n\nPREVIOUS HUMAN DECISIONS (follow them; memory never replaces the code guardrails):\n"
PROMISE = re.compile(r"\b(akan|pasti|dijamin)\s+(dipromosikan|naik(\s+jabatan)?|mendapat\s+promosi)\b|\bjaminan\s+promosi\b|\bminat\b", re.I)


def _int_in(value, low, high) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and low <= value <= high


def memory_check(memory=None) -> Callable:
    """`check` untuk `Memory.write`: aturan lunak fase Development. `memory` (bila ada) dipakai agar program yang dikecualikan
    tidak menghabiskan katalog."""
    def check(entry: dict) -> Optional[str]:
        rule, kind = entry["rule"], entry["rule"].get("kind")
        if kind not in MEMORY_KINDS:
            return f"rule kind must be one of {sorted(MEMORY_KINDS)} (guardrails cannot be set by memory)"
        if entry["category"] != MEMORY_KINDS[kind][0]:
            return f"kind {kind} belongs to category {MEMORY_KINDS[kind][0]}"
        if entry["decision"] != MEMORY_KINDS[kind][1]:
            return f"kind {kind} records a human decision '{MEMORY_KINDS[kind][1]}'"
        if set(rule) - {"kind", "value", "column"}:
            return "a rule may only hold kind, value, column"
        value = rule.get("value")
        if kind == "stagnation_threshold":
            if rule.get("column") not in STAGNATION_RANGE:
                return f"stagnation_threshold column must be one of {list(STAGNATION_RANGE)}"
            low, high = STAGNATION_RANGE[rule["column"]]
            if not _int_in(value, low, high):
                return f"stagnation_threshold for {rule['column']} must be an integer from {low} to {high}"
        if kind == "position_minimum" and not _int_in(value, *POSITION_MINIMUM_RANGE):
            return f"position_minimum must be an integer from {POSITION_MINIMUM_RANGE[0]} to {POSITION_MINIMUM_RANGE[1]}"
        if kind == "program_excluded":
            # di dalam fungsi: katalog ada di development_programs, yang mengimpor modul ini
            from agentic_ds.stages.stage6_analytics.development_programs import PROGRAMS

            if value not in PROGRAMS:
                return f"program_excluded value must be one of {list(PROGRAMS)}"
            excluded = {e["rule"]["value"] for e in memory.rules(AGENT, ANALYSIS, kind)} if memory is not None else set()
            if not set(PROGRAMS) - excluded - {value}:
                return "too broad: at least one development program must stay in the catalogue"
        if kind == "forbidden_phrase" and not phrase_is_specific(value):
            return "the phrase must be specific (at least 3 words and 12 characters)"
        return None
    return check


def remembered_stagnation(memory) -> tuple[dict, list]:
    """Ambang stagnan dari memori (entri terbaru per kolom menang) di atas bawaan, dan id entri yang dipakai."""
    stagnation, used = dict(STAGNATION), {}
    for e in (memory.rules(AGENT, ANALYSIS, "stagnation_threshold") if memory is not None else []):
        stagnation[e["rule"]["column"]] = e["rule"]["value"]
        used[e["rule"]["column"]] = e["id"]
    return stagnation, sorted(used.values())


def priority(table: pd.DataFrame, stagnation: dict = STAGNATION) -> pd.Series:
    """Prioritas pengembangan per baris: tinggi = kesenjangan pelatihan dan stagnan, sedang = salah satu, rendah = tidak keduanya."""
    gap = table["training_gap"] > 0
    stagnant = (table["YearsSinceLastPromotion"] >= stagnation["YearsSinceLastPromotion"]) | (table["YearsInCurrentRole"] >= stagnation["YearsInCurrentRole"])
    return pd.Series(np.select([gap & stagnant, gap | stagnant], [HIGH, MEDIUM], LOW), index=table.index)


@dataclass
class DevelopmentData:
    table: pd.DataFrame                       # satu baris per karyawan, dari graf; kolom `priority` dan `stagnant` dihitung kode
    ladder: dict                              # {posisi: {level: jumlah karyawan}} dari relasi posisi jabatan -> JobLevel
    stagnation: dict = field(default_factory=lambda: dict(STAGNATION))
    hc2_approved: bool = False
    stagnation_memory: list = field(default_factory=list)       # id entri memori yang menetapkan ambang stagnan


def prepare_data(nodes: dict, rels: list, stagnation: dict = None, hc2_approved: bool = False, memory=None) -> DevelopmentData:
    """ValueError bila graf tidak memuat kolom yang dibaca fase ini atau relasi tangga level. Ambang dari `memory` (keputusan HC2)
    menggantikan `stagnation`."""
    used = []
    if memory is not None:
        stagnation, used = remembered_stagnation(memory)
    stagnation = dict(stagnation or STAGNATION)
    table = kg.GraphIndex(nodes, rels).table(ID)
    missing = [c for c in REQUIRED if c not in table.columns]
    if missing:
        raise ValueError(f"the graph does not carry the columns the Development phase reads: {missing}")
    ladder: dict = {}
    source = lambda uid: nodes[uid]["props"].get("source_column")
    for r in rels:                                  # dikenali dari ujungnya: nama relasi dipilih agen KT
        ends = {source(r["a"]): r["a"], source(r["b"]): r["b"]}
        if set(ends) == {POSITION, "JobLevel"}:
            ladder.setdefault(nodes[ends[POSITION]]["props"]["value"], {})[int(nodes[ends["JobLevel"]]["props"]["value"])] = int(r["props"]["weight"])
    if not ladder:
        raise ValueError("the graph has no job position to job level ladder (relation between job position and JobLevel)")
    table = table.copy()
    table["stagnant"] = (table["YearsSinceLastPromotion"] >= stagnation["YearsSinceLastPromotion"]) | (table["YearsInCurrentRole"] >= stagnation["YearsInCurrentRole"])
    table["priority"] = priority(table, stagnation)
    return DevelopmentData(table=table, ladder={k: dict(sorted(v.items())) for k, v in sorted(ladder.items())}, stagnation=stagnation,
                           hc2_approved=hc2_approved, stagnation_memory=used)


def _key_paths(x, prefix: str = "") -> set:
    """Kunci bukti sebagai jalur bertitik (`medians.TrainingTimesLastYear`, `job_level_ladder.2`); isi list tidak diturunkan."""
    out = set()
    if isinstance(x, dict):
        for k, v in x.items():
            out |= {f"{prefix}{k}"} | _key_paths(v, f"{prefix}{k}.")
    return out


def _numbers(x, out: set):
    """Semua angka di bukti (nilai numerik dan angka di dalam teks), termasuk persen dari proporsi 0-1."""
    if isinstance(x, dict):
        for k, v in x.items():
            if isinstance(k, (int, np.integer)):
                out.add(float(k))
            _numbers(v, out)
    elif isinstance(x, (list, tuple)):
        for v in x:
            _numbers(v, out)
    elif isinstance(x, str):
        out |= {float(t.replace(",", ".")) for t in rc.NUMBER.findall(x)}
    else:
        values = rc.numeric_values([x])
        out |= values | {round(v * 100, 1) for v in values if v <= 1}


def _clean(v):
    if isinstance(v, (np.floating, float)):
        return None if np.isnan(v) else round(float(v), 3)
    return kg.clean(v)


class DevelopmentTools(rc.AnalyticsAgentTools):
    """Alat loop tingkat posisi. `IndividualTools` (`development_programs.py`) menurunkan kelas ini untuk loop per karyawan."""
    AGENT, ANALYSIS = AGENT, ANALYSIS

    def __init__(self, data: DevelopmentData, memory=None):
        self.d, self.memory = data, memory
        self.observations = []                           # id observasi yang dicatat agen pada alur ini (ditampilkan di Feedback)
        self.memory_log = [{"tool": "prepare_data", "memory_entry": i, "effect": "stagnation threshold"} for i in data.stagnation_memory]
        minimum = self._rules("position_minimum")
        self.min_position = max([MIN_POSITION, *(e["rule"]["value"] for e in minimum)])
        self.minimum_entries = [e["id"] for e in minimum if e["rule"]["value"] == self.min_position and self.min_position > MIN_POSITION]
        self.evidence, self.position_recommendations = {}, {}
        self.rejections, self.rejected_recommendations, self.hc2_requests = [], [], []
        self.summary = None

    def _rules(self, kind):
        return self.memory.rules(AGENT, ANALYSIS, kind) if self.memory is not None else []

    def _position(self, position):
        rows = self.d.table[self.d.table[POSITION] == position]
        return rows if len(rows) else None

    def data_profile(self):
        t = self.d.table
        counts = t.groupby(POSITION)["priority"].value_counts().unstack(fill_value=0)
        positions = [{"position": p, "employees": int((t[POSITION] == p).sum()), **{k: int(counts.loc[p].get(k, 0)) for k in (HIGH, MEDIUM, LOW)},
                      "external_context": bool(t.loc[t[POSITION] == p, "occupation_code"].notna().any()) if "occupation_code" in t else False}
                     for p in counts.index]
        return {"employees": int(len(t)), "priority_counts": {k: int((t["priority"] == k).sum()) for k in (HIGH, MEDIUM, LOW)},
                "stagnation_threshold": self.d.stagnation, "positions": positions,
                "rule": "high = training below the median of the job position and stagnant; medium = one of the two; no prediction model, no label"}

    def position_evidence(self, position):
        rows = self._position(position)
        if rows is None:
            return {"error": f"unknown position {position!r}; use data_profile"}
        first = rows.iloc[0]
        b = {"position": position, "employees": int(len(rows)), "enough_data": len(rows) >= self.min_position, "minimum_employees": self.min_position,
             "priority_counts": {k: int((rows["priority"] == k).sum()) for k in (HIGH, MEDIUM, LOW)},
             "share_stagnant": round(float(rows["stagnant"].mean()), 3), "stagnation_threshold": self.d.stagnation,
             "medians": {c: _clean(rows[c].median()) for c in NUMERIC}, "job_level_ladder": self.d.ladder.get(position, {}),
             "education_fields": {k: int(v) for k, v in rows["EducationField"].value_counts().head(3).items()},
             "external_context": {c: _clean(first[c]) for c in CONTEXT if c in rows.columns and pd.notna(first[c])} or "no external context for this position"}
        if MIN_POSITION <= len(rows) < self.min_position:
            b["memory"] = self.minimum_entries
            self.memory_log += [{"tool": "position_evidence", "memory_entry": i, "effect": f"{position} below {self.min_position} employees"}
                                for i in self.minimum_entries]
        self.evidence[("position", position)] = b
        return b

    def priority_list(self, position):
        rows = self._position(position)
        if rows is None:
            return {"error": f"unknown position {position!r}; use data_profile"}
        high = rows[rows["priority"] == HIGH].sort_values(["training_gap", "YearsSinceLastPromotion", ID], ascending=[False, False, True])
        return {"position": position, "high_priority": int(len(high)), "shown": PRIORITY_LIST_LIMIT,
                "employees": [{"employee_id": int(r[ID]), "training_gap": _clean(r["training_gap"]), "YearsSinceLastPromotion": int(r["YearsSinceLastPromotion"]),
                               "YearsInCurrentRole": int(r["YearsInCurrentRole"]), "JobLevel": int(r["JobLevel"])} for _, r in high.head(PRIORITY_LIST_LIMIT).iterrows()]}

    def _check(self, kind, subject, summary, recommendations, limits) -> tuple[list, dict]:
        b = self.evidence.get((kind, subject))
        if b is None:
            tool = "position_evidence" if kind == "position" else "employee_evidence"
            return [f"GUARDRAIL: call {tool} for {subject} first; recommendations must rest on that evidence"], {}
        items = recommendations if isinstance(recommendations, list) else []
        problems = [] if isinstance(recommendations, list) and 1 <= len(recommendations) <= 3 else ["give 1 to 3 recommendations"]
        out = {"summary": summary, "recommendations": recommendations, "limits": limits}
        # kunci bukti bertingkat (mis. medians.TrainingTimesLastYear) juga sah
        legal_columns = {c for c in EVIDENCE_COLUMNS if c in json.dumps(b, ensure_ascii=False, default=str)} | _key_paths(b)
        unknown = False
        for i, item in enumerate(items):
            used = (item.get("evidence_columns") or []) if isinstance(item, dict) else []
            if not used:
                problems.append(f"recommendation {i + 1} has no evidence_columns")
            bad = [c for c in used if c not in legal_columns]
            unknown = unknown or bool(bad)
            problems += [f"recommendation {i + 1}: column {c} is not in this evidence" for c in bad]
        if unknown:
            problems.append("evidence_columns must name keys of the evidence; nested keys as dotted paths, e.g. "
                            "'medians.TrainingTimesLastYear', 'priority_counts.high', 'job_level_ladder.2', 'external_context.training_types'")
        text = rc.text_values(out)
        problems += rc.claim_problems(text)
        problems += rc.length_problems(summary, recommendations, limits)
        # limits tidak diperiksa janji: di situlah penafian seperti "tidak ada data minat" ditulis
        promise = PROMISE.search(rc.text_values({"summary": summary, "recommendations": recommendations}))
        if promise:
            problems.append(f"'{promise.group(0)}': no promotion can be promised and there is no data on employee interests")
        for e in self._rules("forbidden_phrase"):
            if normalize(e["rule"]["value"]) in normalize(text):
                problems.append(f"MEMORY {e['id']}: uses a phrase a human rejected ('{e['rule']['value']}')")
                self.memory_log.append({"tool": f"record_{kind}_recommendation", "memory_entry": e["id"], "effect": "rejected phrase"})
        numbers: set = set()
        _numbers(b, numbers)
        parts = [("summary", summary), ("limits", limits)] + [(f"reason {i + 1}", item.get("reason", "") if isinstance(item, dict) else "")
                                                             for i, item in enumerate(items)]
        for name, value in parts:
            problems += [f"{name}: number {n} is not in the evidence" for n in rc.unknown_numbers(str(value), numbers)]
        return problems, out

    def _record(self, store, key, kind, subject, summary, recommendations, limits, extra_problems=()):
        summary, recommendations, limits = rc.unescape_text([summary, recommendations, limits])
        problems, out = self._check(kind, subject, summary, recommendations, limits)
        problems = problems + list(extra_problems)
        if problems:
            self.rejected_recommendations.append({"level": kind, "subject": subject, "problems": problems})
            return {"accepted": False, "problems": problems}
        store[key] = out
        return {"accepted": True}

    def record_position_recommendation(self, position, summary, recommendations, limits):
        b = self.evidence.get(("position", position))
        if b is not None and not b["enough_data"]:
            note = f" (MEMORY {', '.join(b['memory'])})" if b.get("memory") else ""
            self.rejected_recommendations.append({"level": "position", "subject": position, "problems": [f"below {self.min_position} employees{note}"]})
            return {"accepted": False, "problems": [f"position below {self.min_position} employees{note}: no position recommendation"]}
        return self._record(self.position_recommendations, position, "position", position, summary, recommendations, limits)

    def status(self):
        return {"evidence": [f"{k}:{s}" for k, s in self.evidence], "position_recommendations": sorted(self.position_recommendations),
                "rejected_recommendations": len(self.rejected_recommendations), "memory_applied": len(self.memory_log)}

    def finish(self, summary):
        self.summary = str(summary)
        return {"finished": True}


def recommendations(t: DevelopmentTools, keys=None) -> list[dict]:
    """Rekomendasi posisi seperti di `agent_results`; `keys` membatasi ke pasangan (level, subjek) tertentu."""
    recs = [{"level": "position", "subject": k, **v} for k, v in sorted(t.position_recommendations.items())]
    return [r for r in recs if keys is None or (r["level"], r["subject"]) in keys]


def record_parameters() -> dict:
    """Argumen bersama alat rekam rekomendasi posisi dan individu."""
    text = lambda d: {"type": "string", "description": d}
    limit = rc.TEXT_LIMITS
    items = {"type": "array", "items": {"type": "object", "properties": {
        "action": text(f"one sentence, at most {limit['action']} characters"), "evidence_columns": {"type": "array", "items": {"type": "string"}},
        "reason": text(f"one sentence, at most {limit['reason']} characters; do not repeat numbers already in summary")},
        "required": ["action", "evidence_columns", "reason"]}}
    return {"summary": text(f"1 sentence, at most {limit['summary']} characters"),
            "recommendations": items,
            "limits": text(f"limits specific to this subject, at most {limit['limits']} characters; the general limits (association not cause, "
                           "no promised promotion, no data on employee interests) are shown by the code")}


def development_tools(t: DevelopmentTools) -> list[Tool]:
    s = lambda props, req: {"type": "object", "properties": props, "required": req}
    text = {"type": "string"}
    tools = [Tool("data_profile", "Employees, priority counts per job position, the stagnation threshold, and which positions have external context.", s({}, []), t.data_profile),
            Tool("position_evidence", "Evidence for one job position ('Department|JobRole'): priority counts, medians, job level ladder, external O*NET context.",
                 s({"position": text}, ["position"]), t.position_evidence),
            Tool("priority_list", "High-priority employees in one job position (up to 10, largest training gap first).", s({"position": text}, ["position"]), t.priority_list),
            Tool("record_position_recommendation", "Record 1-3 development recommendations for one job position. Checked by code: numbers only from that position's "
                 "evidence, evidence_columns are keys of that evidence (nested keys as dotted paths, e.g. medians.TrainingTimesLastYear), "
                 "no causal claim, no promised promotion, no claim about employee interests, no text longer than its limit.",
                 s({"position": text, **record_parameters()}, ["position", "summary", "recommendations", "limits"]), t.record_position_recommendation),
            Tool("status", "Evidence requested and recommendations recorded so far.", s({}, []), t.status),
            Tool("request_hc2", "Ask for the human decision (Human Cooperate #2). GATED: when refused, do not repeat it; report the status.", s({"summary": text}, ["summary"]), t.request_hc2)]
    if t.memory is not None:
        tools.append(Tool("record_observation", "Record an observation for human review (unverified; NOT binding and never applied to later rounds).",
                          s({"text": {"type": "string", "description": "short observation"}}, ["text"]), t.record_observation))
    tools.append(Tool("finish", "End and hand over to the human with a summary in Indonesian.", s({"summary": text}, ["summary"]), t.finish))
    return tools


SYSTEM = """You are the Development phase of the Analytics Agent for an HR dataset (IBM HR, fictional company). The data is read from the Knowledge Graph:
job positions (department and job role), the job level ladder of each position, the external O*NET context of each position, and development indicators.
There is no promotion label and no prediction model. Priority is computed by code: high = training below the median of the job position AND stagnant.
Write recommendations in Indonesian for HR, with decimals written with a comma; use Indonesian words for programs and training (not English names). Use only numbers that appear in the evidence you requested. Association, not cause. Never promise a promotion
and never mention employee interests (there is no such data). Recommendations are proposals for the human at HC2.
This task covers job positions only; individual recommendations and development programs for high-priority employees are written in a separate
task after this one."""
GOAL = """Analyse development priorities per job position from the Knowledge Graph.
1. Start with data_profile.
2. For every job position with enough employees, call position_evidence and record 1-3 position recommendations that use its job level ladder and,
when present, its external context (competencies, training types, typical next roles).
3. Ask for the human decision with request_hc2, then call finish with a summary that names the positions without recommendations and why."""


def system_prompt(t: DevelopmentTools) -> str:
    remembered = t.memory.context_text(AGENT, ANALYSIS) if t.memory is not None else ""
    return SYSTEM + (MEMORY_HEADER + remembered if remembered else "")


def run_agent(name, data: DevelopmentData, client, out_dir, goal=GOAL, memory=None, max_steps=45, pause=4.0, sleep=None):
    """Loop tingkat posisi. Mengembalikan (alat, meta). `client` membawa anggarannya sendiri; `memory` sama dengan yang dipakai
    `prepare_data`."""
    t = DevelopmentTools(data, memory)
    meta = run_agent_loop(name=name, client=client, tools=development_tools(t), system=system_prompt(t), goal=goal, is_done=lambda: t.summary is not None,
                          out_dir=out_dir, max_steps=max_steps, tool_limit=6, result_limit=5000, history_window=40, pause=pause, sleep=sleep)
    return t, meta
