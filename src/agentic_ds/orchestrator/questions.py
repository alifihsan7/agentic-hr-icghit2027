"""Tanya agen Analytics di gerbang HC2: pertanyaan (hanya baca) dan permintaan revisi rekomendasi.

Alat dirakit ulang dari data alur, jadi agen membaca bukti yang sama dengan tahap 6. Jawaban ditolak bila memuat angka yang tidak
ada di hasil alat atau pertanyaan, klaim sebab, atau pasangan jabatan-departemen di luar graf. Revisi melewati pemeriksa tahap 6
dan baru dipakai bila manusia memilihnya (`revise`) atau lewat `rework`. Biaya memakai sisa batas agen Analytics fase itu."""
from __future__ import annotations

import functools
import json
import time
from pathlib import Path

import pandas as pd

from agentic_ds.common import recommendation_checks as rc
from agentic_ds.common.agent_loop import run_agent_loop
from agentic_ds.common.llm import Tool
from agentic_ds.common.memory import Memory, append_jsonl, read_jsonl
from agentic_ds.orchestrator import agents as ag
from agentic_ds.stages.stage6_analytics import analytics as analytics_stage
from agentic_ds.stages.stage6_analytics import development as an_dev
from agentic_ds.stages.stage6_analytics import development_programs as an_dp
from agentic_ds.stages.stage6_analytics import retention as an_ret

QUESTIONS_FILE = "hc2_questions.jsonl"
ANALYSES = analytics_stage.PHASES
READ_TOOLS = {"retention": ("data_profile", "get_cluster", "cell_evidence", "graph_cell_evidence", "status"),
              "development": ("data_profile", "position_evidence", "priority_list", "employee_evidence", "status")}
RECORD_TOOLS = {"retention": ("record_recommendation",), "development": ("record_position_recommendation", "record_individual_recommendation")}
KINDS = ("question", "revision")
MAX_STEPS, REVISION_STEPS, ANSWER_ATTEMPTS, QUESTION_LIMIT = 8, 16, 3, 1000
SYSTEM = """You answer a human data scientist's question about the results of the Analytics Agent on HR {analysis} data, at the second
Human Cooperate gate, before the human decides. You can only read: call the evidence tools you need, then call answer once.
Rules: answer in Indonesian; use only numbers that appear in tool results or in the question; association, not cause (never claim that
something causes leaving or that an action changes risk); do not compare training scores across departments; if the evidence cannot
answer the question, say so in the answer. The answer is checked by code; when it is rejected, fix the listed problems and call answer
again. Training models, forming clusters, and recording recommendations are not available here."""
REVISION_SYSTEM = """You revise recommendations of the Analytics Agent on HR {analysis} data at the second Human Cooperate gate, at the request
of a human data scientist. Read the original with agent_report, gather evidence with the tools, then record the revised recommendations
with the record tools (same rules and code checks as at stage 6; when a recommendation is rejected, fix the listed problems and record it
again). Each record call replaces the whole unit (cell, position, or employee): include every recommendation of that unit, the unchanged ones copied as they are together with the revised ones. Record only the units the request is about, then call finish_revision once. Rules: Indonesian text; numbers only from
the evidence; association, not cause. If the request cannot be met with the evidence or the rules, record nothing and explain why in
finish_revision. Your revision is a proposal: the human decides whether it replaces the original. Training models and forming clusters
are not available here."""


def questions_path(state: dict) -> Path:
    return Path(state["output_dir"]) / f"round{state.get('round', 1)}" / "stage6_analytics" / QUESTIONS_FILE


def asked(state: dict) -> list[dict]:
    return read_jsonl(questions_path(state))


def revisions(state: dict) -> dict:
    """Revisi yang dapat dipilih di HC2: id -> catatan (hanya yang memuat rekomendasi)."""
    return {q["id"]: q for q in asked(state) if q.get("kind") == "revision" and q["status"] == "revised"}


def remaining_limits(state: dict, analysis: str) -> dict:
    """Batas satu loop agen Analytics dikurangi pemakaian loop utama fase ini di tahap 6 (tanpa loop program, yang punya batasnya sendiri)
    dan pertanyaan sebelumnya untuk fase ini. Hasil lama tanpa `loop_tokens` memakai total fase."""
    limits, used = ag.limits_for(state, "analytics"), analytics_stage.phase_result(state.get("agent_results"), analysis) or {}
    previous = [q for q in asked(state) if q["analysis"] == analysis]
    calls, tokens = used.get("loop_calls", used.get("calls")), used.get("loop_tokens", used.get("tokens"))
    return {"max_calls": int(limits["max_calls"]) - int(calls or 0) - sum(q["calls"] for q in previous),
            "max_tokens": int(limits["max_tokens"]) - int(tokens or 0) - sum(q["tokens"] for q in previous)}


def problem(state: dict, analysis: str, question: str, kind: str = "question") -> str | None:
    """Alasan pertanyaan tidak dapat diajukan (None = boleh)."""
    if kind not in KINDS:
        return f"jenis harus salah satu dari {list(KINDS)}"
    if analysis not in ANALYSES:
        return f"analisis harus salah satu dari {list(ANALYSES)}"
    if not str(question or "").strip():
        return "pertanyaan kosong"
    if len(question) > QUESTION_LIMIT:
        return f"pertanyaan lebih dari {QUESTION_LIMIT} karakter"
    if not phase_ran(state, analysis):
        return f"fase {analysis} agen Analytics tidak berjalan pada alur ini"
    if not budget_left(state, analysis):
        left = remaining_limits(state, analysis)
        return f"sisa batas fase {analysis} agen Analytics habis ({left['max_calls']} panggilan, {left['max_tokens']} token)"
    return None


def phase_ran(state: dict, analysis: str) -> bool:
    """Fase Analytics ini berjalan tanpa gagal pada alur ini."""
    result = analytics_stage.phase_result(state.get("agent_results"), analysis)
    return bool(result) and result.get("status") != ag.FAILED


def budget_left(state: dict, analysis: str) -> bool:
    """Sisa batas fase ini cukup untuk satu sesi tanya atau revisi lagi."""
    left = remaining_limits(state, analysis)
    return left["max_calls"] >= 2 and left["max_tokens"] >= 5000


def _graph(state: dict):
    """Graf alur dari Neo4j (dicocokkan dengan rakitan), sama dengan yang dibaca tahap 6."""
    from agentic_ds.orchestrator.graph import stored_graph                  # di dalam fungsi: graph.py mengimpor modul ini

    return stored_graph(state)


def _memory(state: dict):
    return Memory(state["memory_path"]) if state.get("memory_path") else None


def retention_tools(state: dict) -> an_ret.AnalyticsTools:
    """Alat Retention dengan skor dan cluster yang dipulihkan dari berkas tahap 6 (bukan dilatih ulang). Permintaan HR dan memori sama
    dengan tahap 6, jadi pagar rekam rekomendasi pada permintaan perbaikan juga sama."""
    df, nodes, rels = _graph(state)
    files = state["files"]
    spec = json.loads(Path(files["feature_spec"]).read_text(encoding="utf-8")) if files.get("feature_spec") else []
    result = analytics_stage.phase_result(state["agent_results"], "retention")
    t = an_ret.AnalyticsTools(an_ret.prepare_data(nodes, rels, df.set_index(an_ret.ID)[an_ret.LABEL], list(df.columns), spec),
                              request=result.get("hr_request"), memory=_memory(state))
    settings = result.get("cluster_settings")
    if settings and result.get("risk_file") and Path(result["risk_file"]).is_file():
        risk = pd.read_csv(result["risk_file"]).set_index(an_ret.ID)
        ids = t.d.table[an_ret.ID].astype(int)
        model = settings["model"]
        t.scores[model] = risk.loc[ids, "risk_score"].to_numpy(dtype=float)
        t.clusters = pd.Series(risk.loc[ids, "cluster"].to_numpy(), index=t.d.table.index)
        t.cluster_settings = dict(settings)
        t.cluster_features = t.model_features[model] = list(result.get("cluster_features") or [])
    return t


def development_tools(state: dict) -> an_dp.IndividualTools:
    """Alat fase Development (posisi dan individu, tanpa batasan blok) dari graf alur ini: prioritas dihitung ulang dengan ambang
    stagnan yang dipakai fase itu (tercatat di hasilnya), tanpa model; aturan memori lain dibaca saat ini."""
    _, nodes, rels = _graph(state)
    result = ((state.get("agent_results") or {}).get("analytics") or {}).get("phases", {}).get(an_dev.ANALYSIS) or {}
    return an_dp.IndividualTools(an_dev.prepare_data(nodes, rels, stagnation=result.get("stagnation_threshold")), memory=_memory(state))


def _phase_tools(analysis: str, t) -> list[Tool]:
    """Alat tahap 6 satu fase; fase Development menggabungkan alat loop posisi dan loop individu (nama sama dipakai sekali)."""
    if analysis == "retention":
        return an_ret.analytics_tools(t)
    return list({x.name: x for x in an_dp.individual_tools(t) + an_dev.development_tools(t)}.values())


def _numbers(x, out: set):
    """Semua angka di hasil alat: nilai numerik dan angka di dalam teks; proporsi 0-1 juga sebagai persen."""
    if isinstance(x, dict):
        for v in x.values():
            _numbers(v, out)
    elif isinstance(x, (list, tuple)):
        for v in x:
            _numbers(v, out)
    elif isinstance(x, str):
        out |= {float(tok.replace(",", ".")) for tok in rc.NUMBER.findall(x)}
    else:
        values = rc.numeric_values([x])
        out |= values
        out |= {round(v * 100, 1) for v in values if v <= 1} | {float(round(v * 100)) for v in values if v <= 1}


class QuestionSession:
    """Satu pertanyaan: alat baca yang mencatat hasilnya, alat `answer` yang diperiksa, dan alat laporan agen tahap 6."""

    def __init__(self, state: dict, analysis: str, question: str, tools=None):
        self.analysis, self.question = analysis, question.strip()
        self.result = analytics_stage.phase_result(state["agent_results"], analysis)
        self.t = tools if tools is not None else (retention_tools(state) if analysis == "retention" else development_tools(state))
        self.seen = set()
        _numbers(self.question, self.seen)
        self.answer_text, self.problems, self.attempts = None, [], 0

    def _record(self, out):
        _numbers(out, self.seen)
        return out

    def agent_report(self):
        """Ringkasan dan rekomendasi yang dicatat agen Analytics di tahap 6 (sama dengan yang tampil di gerbang HC2)."""
        recs = self.result.get("recommendations") or []
        return self._record({"summary": self.result.get("summary"), "recommendations": recs,
                             "note": "written by the Analytics Agent at stage 6; checked by code but not yet reviewed by the human"})

    def answer(self, text):
        self.attempts += 1
        text = str(text or "").strip()
        problems = [] if text else ["the answer is empty"]
        problems += [f"number {n} does not appear in any tool result or in the question" for n in rc.unknown_numbers(text, self.seen)]
        problems += rc.claim_problems(text)
        if self.analysis == "retention":
            problems += self.t._role_department_problems(text)
        elif an_dev.PROMISE.search(text):
            problems.append(f"'{an_dev.PROMISE.search(text).group(0)}': no promotion can be promised and there is no data on employee interests")
        self.problems = problems
        if problems:
            left = ANSWER_ATTEMPTS - self.attempts
            return {"accepted": False, "problems": problems, "attempts_left": left}
        self.answer_text = text
        return {"accepted": True}

    def done(self) -> bool:
        return self.answer_text is not None or self.attempts >= ANSWER_ATTEMPTS

    def tool_list(self) -> list[Tool]:
        base = _phase_tools(self.analysis, self.t)
        def wrap(f):
            @functools.wraps(f)                                                   # tanda tangan tetap terbaca `tolerant`
            def recorded(*a, **k):
                return self._record(f(*a, **k))
            return recorded
        tools = [Tool(x.name, x.description, x.parameters, wrap(x.func)) for x in base if x.name in READ_TOOLS[self.analysis]]
        tools.append(Tool("agent_report", "The summary and recommendations the Analytics Agent recorded at stage 6 (what the human sees at HC2).",
                          {"type": "object", "properties": {}}, self.agent_report))
        tools.append(Tool("answer", "Give the final answer in Indonesian. Checked by code: every number must appear in a tool result or the "
                          "question; no causal claims. When rejected, fix the problems and call answer again.",
                          {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}, self.answer))
        return tools


class RevisionSession(QuestionSession):
    """Satu permintaan perbaikan: alat baca, alat rekam rekomendasi tahap 6 (pemeriksa sama), dan `finish_revision`. Hanya rekomendasi
    yang diterima kode selama sesi ini yang menjadi revisi."""

    def __init__(self, state: dict, analysis: str, question: str, tools=None):
        super().__init__(state, analysis, question, tools)
        self.keys, self.rejected, self.summary = set(), 0, None

    @staticmethod
    def _key(name, args) -> tuple:
        if name == "record_recommendation":
            return args.get("phase"), args.get("cluster")
        if name == "record_position_recommendation":
            return "position", args.get("position")
        return "individual", int(args.get("employee_id"))

    def _original_count(self, key) -> int:
        """Jumlah butir unit yang sama di hasil sekarang (0 bila unit baru)."""
        for u in self.result.get("recommendations") or []:
            own = (u.get("phase"), u.get("cluster")) if "phase" in u else (u.get("level"), int(u["subject"]) if u.get("level") == "individual" else u.get("subject"))
            if own == key:
                return len([x for x in u.get("recommendations") or [] if isinstance(x, dict)])
        return 0

    def finish_revision(self, summary):
        self.summary = str(summary or "").strip()
        return {"finished": True, "recorded": len(self.keys)}

    def done(self) -> bool:
        return self.summary is not None

    def revised(self) -> list[dict]:
        return ag.retention_cells(self.t, self.keys) if self.analysis == "retention" else an_dp.recommendations(self.t, self.keys)

    def tool_list(self) -> list[Tool]:
        base = _phase_tools(self.analysis, self.t)
        def wrap(x):
            @functools.wraps(x.func)                                              # tanda tangan tetap terbaca `tolerant`
            def call(*a, **k):
                if x.name in RECORD_TOOLS[self.analysis]:
                    before, items = self._original_count(self._key(x.name, k)), k.get("recommendations")
                    if isinstance(items, list) and len(items) < before:      # rekaman mengganti seluruh unit: butir lama tidak boleh hilang diam-diam
                        self.rejected += 1
                        return {"accepted": False, "problems": [f"this unit has {before} recommendations and a record replaces the whole unit; "
                                                                f"include the unchanged ones too (you sent {len(items)})"]}
                out = x.func(*a, **k)
                if x.name not in RECORD_TOOLS[self.analysis]:
                    return out
                if out.get("accepted"):
                    self.keys.add(self._key(x.name, k))
                else:
                    self.rejected += 1
                return out
            return call
        allowed = READ_TOOLS[self.analysis] + RECORD_TOOLS[self.analysis]
        tools = [Tool(x.name, x.description, x.parameters, wrap(x)) for x in base if x.name in allowed]
        tools.append(Tool("agent_report", "The summary and recommendations the Analytics Agent recorded at stage 6 (what the human sees at HC2).",
                          {"type": "object", "properties": {}}, self.agent_report))
        tools.append(Tool("finish_revision", "End: say in Indonesian what was revised and why, or why the request could not be met.",
                          {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]}, self.finish_revision))
        return tools


def ask(state: dict, analysis: str, question: str, settings: ag.AgentSettings, tools=None, kind: str = "question") -> dict:
    """Menjalankan satu pertanyaan atau permintaan perbaikan dan mencatatnya. Mengembalikan catatan {id, kind, question, status, ...}."""
    error = problem(state, analysis, question, kind)
    if error:
        raise ValueError(error)
    f = questions_path(state)
    f.parent.mkdir(parents=True, exist_ok=True)
    qid = f"Q-{len(asked(state)) + 1:03d}"
    session = (RevisionSession if kind == "revision" else QuestionSession)(state, analysis, question, tools)
    limits = remaining_limits(state, analysis)
    folder = f.parent / "hc2_questions" / qid
    client = settings.client(f"hc2_{qid}_{analysis}", folder, limits)
    if kind == "revision":
        goal = (f"Revision request from the human data scientist:\n{session.question}\n\nRead agent_report and the evidence, record the "
                "revised recommendations, then call finish_revision.")
        system, steps = REVISION_SYSTEM.format(analysis=analysis), REVISION_STEPS
    else:
        goal = f"Question from the human data scientist:\n{session.question}\n\nGather evidence with the tools, then call answer."
        system, steps = SYSTEM.format(analysis=analysis), MAX_STEPS
    meta = run_agent_loop(name=f"hc2_{qid}_{analysis}", client=client, tools=session.tool_list(), system=system, goal=goal,
                          is_done=session.done, out_dir=folder, max_steps=steps, pause=settings.pause, sleep=settings.sleep)
    record = {"id": qid, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "point": "HC2", "kind": kind, "round": state.get("round", 1),
              "analysis": analysis, "question": session.question}
    if kind == "revision":
        revised = session.revised()
        record.update(answer=session.summary, recommendations=revised, rejected_recommendations=session.rejected,
                      status="revised" if revised else "no_revision", problems=[])
    else:
        status = "answered" if session.answer_text is not None else ("rejected" if session.attempts >= ANSWER_ATTEMPTS else "no_answer")
        record.update(answer=session.answer_text, status=status, problems=session.problems if session.answer_text is None else [],
                      answer_attempts=session.attempts)
    record.update(loop_status=meta.get("status"), steps=int(meta.get("steps") or 0), calls=int(meta.get("calls") or 0),
                  tokens=int(meta.get("tokens") or 0), limits=limits, trace=str(folder))
    append_jsonl(f, record)
    return record


def _key(r: dict) -> tuple:
    return (r.get("phase"), r.get("cluster")) if "phase" in r else (r.get("level"), r.get("subject"))


def revision_problem(state: dict, ids) -> str | None:
    """Revisi yang dipilih di HC2 harus ada, memuat rekomendasi, dan paling banyak satu per analisis."""
    if not isinstance(ids, list):
        return "revisions must be a list of revision ids"
    available = revisions(state)
    unknown = [i for i in ids if i not in available]
    if unknown:
        return f"unknown revisions {unknown}; choose from {sorted(available)}"
    analyses = [available[i]["analysis"] for i in ids]
    if len(set(analyses)) != len(analyses):
        return "choose at most one revision per analysis"
    return None


def apply_revisions(state: dict, ids: list) -> dict:
    """`agent_results` dengan revisi terpilih pada fase Analytics yang direvisi: sel yang sama (fase karier, cluster) diganti, butir baru ditambah. Rekomendasi
    tahap 6 disimpan utuh di `stage6_recommendations`."""
    results, available = dict(state.get("agent_results") or {}), revisions(state)
    for qid in ids:
        rev = available[qid]
        agent = dict(results["analytics"])
        phases = dict(agent["phases"])
        r = phases[rev["analysis"]]
        original = r.get("stage6_recommendations", r.get("recommendations") or [])
        current = r.get("recommendations") or []          # revisi sebelumnya (HC2 rework) tetap, kecuali butir yang sama diganti lagi
        replaced = {_key(x): {**x, "revision": qid} for x in rev["recommendations"]}
        merged = [replaced.pop(_key(x), x) for x in current] + list(replaced.values())
        phases[rev["analysis"]] = {**r, "stage6_recommendations": original, "recommendations": merged, "revision": qid}
        results["analytics"] = {**agent, "phases": phases}
    return results
