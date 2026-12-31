"""Tahap 6, fase Development: loop per blok untuk rekomendasi individu dan program pengembangan karyawan prioritas tinggi.

Karyawan dipilih kode, bukan agen. Satu program dari katalog tertutup dan paling banyak satu pendamping; agen hanya memilih di
antara program yang syaratnya terpenuhi (`eligible_programs`)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from agentic_ds.common.agent_loop import run_agent_loop
from agentic_ds.common.llm import Tool
from agentic_ds.stages.stage3_enrichment.external_context import TRAINING_TYPES
from agentic_ds.stages.stage6_analytics import development as dev

ID, POSITION, HIGH = dev.ID, dev.POSITION, dev.HIGH
INDIVIDUAL_LIMIT, BLOCK_SIZE = 20, 10
NOT_REVIEWED = "not_reviewed"
# Katalog program pengembangan; syarat di `eligible_programs`.
PROGRAMS = {
    "targeted_training": {"title": "Targeted training for the job position", "rule": "training_gap > 0 (below the training median of the position)",
                          "source": "Arthur et al. (2003), Journal of Applied Psychology 88(2)"},
    "promotion_readiness": {"title": "Promotion readiness review", "rule": "YearsSinceLastPromotion at or above the stagnation threshold and JobLevel "
                            "below the highest level of the position", "source": "Ference, Stoner, & Warren (1977), Academy of Management Review 2(4)"},
    "job_rotation": {"title": "Job rotation within the department", "rule": "YearsInCurrentRole at or above the stagnation threshold and another "
                     "position in the department has the employee's JobLevel", "source": "Campion, Cheraskin, & Stevens (1994), Academy of Management Journal 37(6)"},
    "mentoring": {"title": "Mentoring by a senior employee", "rule": "JobLevel <= 2 or TotalWorkingYears at or below the lower quartile",
                  "source": "Allen et al. (2004), Journal of Applied Psychology 89(1)"},
    "stretch_assignment": {"title": "Stretch assignment", "rule": "PerformanceRating 4 and stagnant",
                           "source": "McCall, Lombardo, & Morrison (1988), The Lessons of Experience"},
    "certification_support": {"title": "Certification or further education support", "rule": "the position has O*NET context, and Education is below "
                              "its typical education or its training types include certification", "source": "O*NET OnLine, Education and Training & Credentials"},
}
NO_PROGRAM = "none"
# Penyebutan program di teks rekomendasi individu (id, judul Inggris, padanan Indonesia).
# shortcut: pola kata tidak paham negasi ("tanpa rotasi" tetap terhitung); ganti dengan daftar program per butir bila sering salah tolak.
PROGRAM_MENTIONS = {
    "targeted_training": re.compile(r"targeted[ _]training|pelatihan terarah", re.I),
    "promotion_readiness": re.compile(r"promotion[ _]readiness|kesiapan", re.I),
    "job_rotation": re.compile(r"job[ _]rotation|rotasi", re.I),
    "mentoring": re.compile(r"mentor", re.I),
    "stretch_assignment": re.compile(r"stretch|penugasan (?:tambahan|menantang)", re.I),
    "certification_support": re.compile(r"certification[ _]support|sertifikasi|pendidikan lanjut", re.I),
}
# "level 5", "jenjang 3-4", "Lv 3 dan 4" di aksi rekomendasi individu.
# shortcut: posisi hanya dikenali dalam bentuk 'Departemen|Jabatan'; tambah nama jabatan saja bila model sering menulisnya begitu.
LEVEL_MENTION = re.compile(r"\b(?:level|lv\.?|jenjang|joblevel)\s*\d(?:\s*(?:-|–|,|dan|atau|and|or)\s*\d)*", re.I)
MENTORING_LEVEL = 2
# Education dataset IBM: 1 Below College, 2 College, 3 Bachelor, 4 Master, 5 Doctor; urutan penting (master sebelum bachelor).
EDUCATION_LEVELS = [(re.compile(r"doctor|professional degree", re.I), 5), (re.compile(r"master", re.I), 4),
                    (re.compile(r"bachelor|baccalaureate", re.I), 3), (re.compile(r"associate|some college|post-secondary|certificate", re.I), 2),
                    (re.compile(r"high school|less than", re.I), 1)]
PROGRAM_FILE_COLUMNS = [ID, POSITION, "JobLevel", "development_program", "supporting_program", "program_basis", "supporting_program_basis",
                        "training_focus", "review_status"]
# Aksi pelatihan terarah menyebut kompetensi kunci O*NET posisi karyawan; milik posisi lain ditolak. O*NET berlaku untuk pasar kerja AS.
CONTENT_PROGRAM = "targeted_training"
TRAINING_TYPE_MENTIONS = {t: re.compile(r"\b" + t.replace("_", r"[ _]") + r"\b", re.I) for t in TRAINING_TYPES}


def context_items(value) -> list[str]:
    """Butir konteks yang disimpan graf sebagai teks dipisah '; ' ("Sales and Marketing; Customer and Personal Service")."""
    return [x.strip() for x in str(value or "").split(";") if x.strip()] if isinstance(value, str) else []


def education_level(text) -> int | None:
    """Level `Education` IBM dari butir pertama pendidikan lazim O*NET ("Bachelor's degree required" -> 3); None bila tidak dikenal."""
    first = str(text or "").split(";")[0]
    return next((level for pattern, level in EDUCATION_LEVELS if pattern.search(first)), None)


def select_employees(data: dev.DevelopmentData, n: int = INDIVIDUAL_LIMIT) -> list[int]:
    """Karyawan prioritas tinggi, paling banyak `n`, bergiliran antarposisi agar posisi kecil tetap terwakili; di dalam posisi
    mengikuti urutan `priority_list`."""
    n = int(n)
    if n < 1:
        raise ValueError("n must be at least 1")
    t = data.table[data.table["priority"] == HIGH]
    queues = [list(g.sort_values(["training_gap", "YearsSinceLastPromotion", ID], ascending=[False, False, True])[ID].astype(int))
              for _, g in sorted(t.groupby(POSITION), key=lambda x: x[0])]
    out = []
    while len(out) < n and any(queues):
        for q in queues:
            if q and len(out) < n:
                out.append(q.pop(0))
    return out


class IndividualTools(dev.DevelopmentTools):
    """Alat rekomendasi individu. `batch_ids` membatasi karyawan yang boleh dilihat dan dicatat di satu blok; None (sesi tanya dan
    revisi HC2) = semua karyawan prioritas tinggi, dengan batas `individual_limit` per sesi."""

    def __init__(self, data: dev.DevelopmentData, batch_ids=None, memory=None, individual_limit: int = INDIVIDUAL_LIMIT):
        super().__init__(data, memory)
        self.batch = None if batch_ids is None else {int(i) for i in batch_ids}
        self.individual_limit = individual_limit
        self.excluded = {e["rule"]["value"]: e["id"] for e in self._rules("program_excluded")}
        self.junior_years = float(data.table["TotalWorkingYears"].quantile(.25))      # syarat mentoring: kuartil bawah pengalaman
        column = data.table.get("key_competencies", pd.Series(dtype=object))
        self.all_competencies = sorted({c for v in column.dropna().unique() for c in context_items(v)})
        self.individual_recommendations = {}

    def _next_levels(self, row) -> dict:
        """Level di atas level karyawan: dalam posisi yang sama, atau di posisi lain di departemen yang sama (tangga dari graf)."""
        level, position, department = int(row["JobLevel"]), row[POSITION], row["Department"]
        same = [lv for lv in self.d.ladder.get(position, {}) if lv > level]
        if same:
            return {"within_position": same}
        other = {p: [lv for lv in lv_counts if lv > level] for p, lv_counts in self.d.ladder.items()
                 if p != position and p.split("|", 1)[0] == department}
        return {"within_position": [], "other_positions_in_department": {p: lvs for p, lvs in other.items() if lvs}}

    def eligible_programs(self, row) -> dict:
        """Program -> kolom dasar yang memenuhi syaratnya untuk karyawan ini (hanya program yang memenuhi syarat)."""
        th, position = self.d.stagnation, row[POSITION]
        promotion = row["YearsSinceLastPromotion"] >= th["YearsSinceLastPromotion"]
        in_role = row["YearsInCurrentRole"] >= th["YearsInCurrentRole"]
        levels = self.d.ladder.get(position, {})
        # rotasi tetap di level karyawan: posisi lain di departemen yang sama harus memuat level itu (bukan naik, bukan turun)
        other_positions = [p for p, lv in self.d.ladder.items() if p != position and p.split("|", 1)[0] == row["Department"]
                           and int(row["JobLevel"]) in lv]
        out = {}
        if row["training_gap"] > 0:
            out["targeted_training"] = ["training_gap", "TrainingTimesLastYear"]
        if promotion and levels and row["JobLevel"] < max(levels):
            out["promotion_readiness"] = ["YearsSinceLastPromotion", "JobLevel", "job_level_ladder"]
        if in_role and other_positions:
            out["job_rotation"] = ["YearsInCurrentRole"]
        mentoring = [c for c, ok in (("JobLevel", row["JobLevel"] <= MENTORING_LEVEL), ("TotalWorkingYears", row["TotalWorkingYears"] <= self.junior_years)) if ok]
        if mentoring:
            out["mentoring"] = mentoring
        if row["PerformanceRating"] == 4 and (promotion or in_role):
            out["stretch_assignment"] = ["PerformanceRating"] + ["YearsSinceLastPromotion"] * bool(promotion) + ["YearsInCurrentRole"] * bool(in_role)
        if pd.notna(row.get("occupation_code")):
            typical = education_level(row.get("typical_education"))
            certification = ["Education", "typical_education"] * bool(typical is not None and row["Education"] < typical)
            certification += ["training_types"] * ("certification" in str(row.get("training_types") or ""))
            if certification:
                out["certification_support"] = certification
        for pid in sorted(set(out) & set(self.excluded)):
            del out[pid]
            self.memory_log.append({"tool": "eligible_programs", "memory_entry": self.excluded[pid], "effect": f"left out {pid}"})
        return out

    def _outside_batch(self, eid, tool) -> dict | None:
        if self.batch is None or eid in self.batch:
            return None
        self.rejections.append({"tool": tool, "employee_id": eid, "reason": "outside the batch"})
        return {"error": f"GUARDRAIL: employee {eid} is not in this batch; work only on the employees in the task"}

    def employee_evidence(self, employee_id):
        try:
            eid = int(employee_id)
        except (TypeError, ValueError):
            return {"error": "employee_id must be a number"}
        outside = self._outside_batch(eid, "employee_evidence")
        if outside:
            return outside
        rows = self.d.table[self.d.table[ID] == eid]
        if not len(rows):
            return {"error": f"unknown employee {eid}"}
        r = rows.iloc[0]
        if r["priority"] != HIGH:
            return {"error": f"GUARDRAIL: employee {eid} is not high priority ({r['priority']}); individual evidence is only for high priority"}
        position = self._position(r[POSITION])
        b = {"employee_id": eid, "position": r[POSITION], "priority": HIGH, **{c: dev._clean(r[c]) for c in dev.NUMERIC},
             "Education": dev._clean(r["Education"]), "EducationField": r["EducationField"], "PerformanceRating": dev._clean(r["PerformanceRating"]),
             "position_training_median": dev._clean(position["TrainingTimesLastYear"].median()), "stagnation_threshold": self.d.stagnation,
             "job_level_ladder": self.d.ladder.get(r[POSITION], {}), "next_levels": self._next_levels(r),
             "external_context": {c: dev._clean(r[c]) for c in dev.CONTEXT if c in rows.columns and pd.notna(r[c])} or "no external context for this position",
             "eligible_programs": {pid: {"title": PROGRAMS[pid]["title"], "basis": cols} for pid, cols in self.eligible_programs(r).items()}}
        self.evidence[("individual", eid)] = b
        return b

    def _level_problems(self, b, recommendations, program, supporting) -> list:
        """Aksi tidak mengarah ke level di atas JobLevel karyawan kecuali promotion_readiness dicatat (HC2-003: itu usulan naik
        jabatan terselubung)."""
        if "promotion_readiness" in (program, supporting):
            return []
        level = int(b["JobLevel"])
        problems = []
        for i, item in enumerate(recommendations if isinstance(recommendations, list) else []):
            action = str(item.get("action") or "") if isinstance(item, dict) else ""
            higher = sorted({int(d) for m in LEVEL_MENTION.finditer(action) for d in re.findall(r"\d", m.group(0)) if int(d) > level})
            positions = [p for p, levels in self.d.ladder.items() if p in action and levels and min(int(x) for x in levels) > level]
            if higher or positions:
                target = ", ".join([f"level {x}" for x in higher] + positions)
                problems.append(f"recommendation {i + 1}: the action points to {target}, above the employee's JobLevel {level}; job_rotation and "
                                "stretch_assignment stay at the current level, a higher level is only discussed under promotion_readiness")
        return problems

    @staticmethod
    def _text_program_problems(summary, recommendations, program, supporting) -> list:
        """Program yang disebut di ringkasan, aksi, atau alasan harus program utama atau pendamping yang dicatat (HC2-002)."""
        items = recommendations if isinstance(recommendations, list) else []
        text = " ".join([str(summary or "")] + [str(it.get(k) or "") for it in items if isinstance(it, dict) for k in ("action", "reason")])
        recorded = {program, supporting}
        problems = []
        for pid, pattern in PROGRAM_MENTIONS.items():
            m = pattern.search(text)
            if m and pid not in recorded:
                problems.append(f"the text mentions program {pid} ('{m.group(0)}') but it is neither program nor supporting_program; "
                                "record it as supporting_program when it is eligible, or remove it from the text")
        return problems

    def _training_focus(self, b, recommendations) -> tuple[list, list]:
        """(kompetensi posisi karyawan yang disebut di aksi, masalah). Kompetensi dan jenis pelatihan dicari di seluruh teks butir."""
        context = b["external_context"] if isinstance(b["external_context"], dict) else {}
        own, own_types = context_items(context.get("key_competencies")), context_items(context.get("training_types"))
        items = [it for it in (recommendations if isinstance(recommendations, list) else []) if isinstance(it, dict)]
        actions = " ".join(str(it.get("action") or "") for it in items)
        text = " ".join(str(it.get(k) or "") for it in items for k in ("action", "reason"))
        named = lambda name, s: name.lower() in s.lower()
        focus = [c for c in own if named(c, actions)]
        problems = [f"the text names competency '{c}', which is not a key competency of this employee's position; use only {own}"
                    for c in self.all_competencies if c not in own and named(c, text)]
        problems += [f"the text names training type '{t}', which is not a training type of this employee's position; use only {own_types}"
                     for t, pattern in TRAINING_TYPE_MENTIONS.items() if own_types and t not in own_types and pattern.search(text)]
        return focus, problems

    def _content_problems(self, b, program, supporting, focus) -> list:
        """targeted_training menyebut isinya: minimal satu kompetensi kunci posisi di aksi (bila posisi punya konteks O*NET)."""
        context = b["external_context"] if isinstance(b["external_context"], dict) else {}
        own = context_items(context.get("key_competencies"))
        if CONTENT_PROGRAM not in (program, supporting) or not own or focus:
            return []
        return [f"{CONTENT_PROGRAM} needs its content: an action must name at least one key competency of the employee's position, "
                f"written exactly as in external_context.key_competencies: {own}"]

    def _program_problems(self, b, program, supporting) -> list:
        eligible = b["eligible_programs"]
        if program == NO_PROGRAM:
            return [f"a program is eligible for this employee; choose one of {sorted(eligible)} instead of {NO_PROGRAM}"] if eligible else []
        problems = []
        if program not in PROGRAMS:
            problems.append(f"program '{program}' is not in the catalogue {sorted(PROGRAMS)}")
        elif program not in eligible:
            problems.append(f"program '{program}' is not eligible for this employee; eligible: {sorted(eligible)}")
        if supporting is not None:
            if supporting == program:
                problems.append("supporting_program must differ from the main program")
            elif supporting not in eligible:
                problems.append(f"supporting_program '{supporting}' is not eligible for this employee; eligible: {sorted(eligible)}")
        return problems

    def record_individual_recommendation(self, employee_id, summary, recommendations, limits, program=None, supporting_program=None):
        try:
            eid = int(employee_id)
        except (TypeError, ValueError):
            return {"accepted": False, "problems": ["employee_id must be a number"]}
        outside = self._outside_batch(eid, "record_individual_recommendation")
        if outside:
            return {"accepted": False, "problems": [outside["error"]]}
        if eid not in self.individual_recommendations and len(self.individual_recommendations) >= self.individual_limit:
            self.rejections.append({"tool": "record_individual_recommendation", "employee_id": eid, "reason": "individual limit reached"})
            return {"accepted": False, "problems": [f"GUARDRAIL: at most {self.individual_limit} individual recommendations per run"]}
        b = self.evidence.get(("individual", eid))
        supporting = supporting_program if supporting_program not in (None, "") else None
        focus, problems = self._training_focus(b, recommendations) if b is not None else ([], [])
        problems += (self._program_problems(b, program, supporting) + self._text_program_problems(summary, recommendations, program, supporting)
                     + self._level_problems(b, recommendations, program, supporting) + self._content_problems(b, program, supporting, focus)
                     if b is not None else [])
        result = self._record(self.individual_recommendations, eid, "individual", eid, summary, recommendations, limits, problems)
        if result["accepted"]:
            basis = lambda pid: b["eligible_programs"][pid]["basis"] if pid in b["eligible_programs"] else []
            self.individual_recommendations[eid].update(program=program, supporting_program=supporting, program_basis=basis(program),
                                                        supporting_program_basis=basis(supporting),
                                                        training_focus=focus if CONTENT_PROGRAM in (program, supporting) else [])
        return result

    def status(self):
        out = {**super().status(), "individual_recommendations": sorted(self.individual_recommendations), "individual_limit": self.individual_limit}
        if self.batch is not None:
            out["not_recorded"] = sorted(self.batch - set(self.individual_recommendations))
        return out


def recommendations(t: IndividualTools, keys=None) -> list[dict]:
    """Rekomendasi posisi lalu individu seperti di `agent_results`; `keys` membatasi ke pasangan (level, subjek) tertentu."""
    individual = [{"level": "individual", "subject": k, **v} for k, v in sorted(t.individual_recommendations.items())]
    return dev.recommendations(t, keys) + [r for r in individual if keys is None or (r["level"], r["subject"]) in keys]


def individual_tools(t: IndividualTools) -> list[Tool]:
    s = lambda props, req: {"type": "object", "properties": props, "required": req}
    text = {"type": "string"}
    tools = [Tool("employee_evidence", "Evidence for one high-priority employee in the task: values, the position's training median, next levels in the ladder, "
                  "external context, and the development programs this employee is eligible for (computed by code). Other employees are rejected.",
                  s({"employee_id": {"type": "integer"}}, ["employee_id"]), t.employee_evidence),
             Tool("record_individual_recommendation", "Record 1-3 development recommendations and ONE development program for one employee in the task. "
                  "Checked by code: numbers only from that employee's evidence, evidence_columns are keys of that evidence (nested keys as dotted paths), "
                  "no causal claim, no promised promotion, no claim about employee interests; program and supporting_program must be in eligible_programs "
                  "of employee_evidence; every program the summary, actions, or reasons mention must be the program or the supporting_program; "
                  "with targeted_training an action names at least one key competency of the employee's position (external_context.key_competencies); "
                  "competencies or training types of other positions are rejected.",
                  s({"employee_id": {"type": "integer"}, **dev.record_parameters(),
                     "program": {"type": "string", "description": f"one id from eligible_programs, or {NO_PROGRAM} only when none is eligible"},
                     "supporting_program": {"type": "string", "description": "optional: one other id from eligible_programs"}},
                    ["employee_id", "summary", "recommendations", "limits", "program"]),
                  t.record_individual_recommendation),
             Tool("status", "Employees recorded so far and who in the task is not yet recorded.", s({}, []), t.status)]
    if t.memory is not None:
        tools.append(Tool("record_observation", "Record an observation for human review (unverified; NOT binding and never applied to later rounds).",
                          s({"text": {"type": "string", "description": "short observation"}}, ["text"]), t.record_observation))
    tools.append(Tool("finish", "End this task with a short summary in Indonesian: employees recorded, submissions rejected, limits of the evidence.",
                      s({"summary": text}, ["summary"]), t.finish))
    return tools


SYSTEM = """You are the Development phase of the Analytics Agent for an HR dataset (IBM HR, fictional company), writing individual development
recommendations for high-priority employees chosen by code (training below the median of the job position AND stagnant). The data is read from
the Knowledge Graph. There is no promotion label and no prediction model. Write recommendations in Indonesian for HR, with decimals written with a comma; use Indonesian words for programs and training (e.g. "pelatihan terarah", "tinjauan kesiapan promosi", "rotasi kerja"), not English names. Use only numbers that appear
in the evidence you requested. Association, not cause. Never promise a promotion and never mention employee interests (there is no such data).
Recommendations are proposals for the human at HC2.
Each individual recommendation carries ONE development program from the closed catalogue, chosen only among the employee's eligible_programs
(eligibility is computed by code); a supporting program is optional. The text of an individual recommendation may only describe the programs
you record: when an action is a second eligible program (for example rotation, mentoring, certification), record it as supporting_program;
do not mention a third program. job_rotation and stretch_assignment stay at the employee's current JobLevel; an action may point to a higher
level or to a position that starts above it only when promotion_readiness is recorded, and then only as a readiness review.
When targeted_training is recorded (as program or supporting_program) and the position has external context, the training action must
say what is trained: name 1-2 key competencies of the employee's position exactly as written in external_context.key_competencies, and
optionally one of its training_types. Never name competencies or training types of another position. The external context is O*NET (US).
You may call several tools at once when they do not depend on each other. When a recommendation is rejected, read the problems, fix them,
and record it again."""


def goal(ids) -> str:
    return ("Give individual development recommendations for EVERY employee below (EmployeeNumber): " + ", ".join(str(i) for i in ids) +
            ".\nFor each employee call employee_evidence, then record_individual_recommendation using the training gap, the next levels in the "
            "ladder, and the most relevant eligible program. When all are recorded, call finish.")


def system_prompt(t: IndividualTools) -> str:
    remembered = t.memory.context_text(dev.AGENT, dev.ANALYSIS) if t.memory is not None else ""
    return SYSTEM + (dev.MEMORY_HEADER + remembered if remembered else "")


def run_agent(name, data: dev.DevelopmentData, ids, client, out_dir, memory=None, max_steps=45, pause=4.0, sleep=None):
    """Satu blok karyawan. Mengembalikan (alat, meta)."""
    t = IndividualTools(data, ids, memory)
    meta = run_agent_loop(name=name, client=client, tools=individual_tools(t), system=system_prompt(t), goal=goal(ids), is_done=lambda: t.summary is not None,
                          out_dir=out_dir, max_steps=max_steps, tool_limit=6, result_limit=5000, history_window=40, pause=pause, sleep=sleep)
    return t, meta


def run_blocks(name, data: dev.DevelopmentData, ids, client_factory, out_dir, memory=None, token_total_limit=600_000, block_size=BLOCK_SIZE,
               pause=4.0, sleep=None) -> dict:
    """Memproses karyawan per blok; tiap blok disimpan agar putaran yang terputus dapat dilanjutkan. Berhenti sebelum blok
    berikutnya bila total token melewati `token_total_limit`."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ids = list(ids)
    blocks = [ids[i:i + block_size] for i in range(0, len(ids), block_size)]
    merged, metas, status = {}, [], "finished"
    tokens = steps = rejected = guardrail = memory_applied = 0
    observations = []
    for k, block in enumerate(blocks):
        f = out / f"result_{name}_b{k:02d}.json"
        if f.exists():
            d = json.loads(f.read_text(encoding="utf-8"))
            metas.append({**d["meta"], "skipped": True})
        else:
            if tokens >= token_total_limit:
                status = "stopped: total token limit"
                break
            block_name = f"{name}_b{k:02d}"
            t, m = run_agent(block_name, data, block, client_factory(block, block_name), out, memory=memory, pause=pause, sleep=sleep)
            d = {"meta": {**m, "block": k, "n": len(block)}, "block_ids": block,
                 "recommendations": {str(i): v for i, v in t.individual_recommendations.items()},
                 "rejected_recommendations": t.rejected_recommendations, "guardrail_rejections": t.rejections,
                 "memory_log": t.memory_log, "observations": t.observations, "agent_summary": t.summary}
            f.write_text(json.dumps(d, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
            metas.append(d["meta"])
        merged.update({int(i): v for i, v in d["recommendations"].items()})
        tokens += int(d["meta"].get("tokens") or 0)
        steps += int(d["meta"].get("steps") or 0)
        rejected += len(d["rejected_recommendations"])
        guardrail += len(d["guardrail_rejections"])
        memory_applied += sum(x["tool"] != "prepare_data" for x in d["memory_log"])     # ambang stagnan sudah dihitung di loop posisi
        observations += d["observations"]
        if d["meta"]["status"] != "finished" and status == "finished":
            status = d["meta"]["status"]
    return {"status": status, "recommendations": merged, "blocks": metas, "tokens": tokens, "steps": steps, "rejected_recommendations": rejected,
            "guardrail_rejections": guardrail, "memory_applied": memory_applied, "observations": observations}


def recommendations_frame(data: dev.DevelopmentData, ids, recommendations: dict) -> pd.DataFrame:
    """Program pengembangan per karyawan yang tercatat, urut `ids` (urutan pilihan kode); dasar program sebagai kolom dipisah koma."""
    table = data.table.set_index(ID)
    rows = [{ID: i, POSITION: table.loc[i, POSITION], "JobLevel": int(table.loc[i, "JobLevel"]), "development_program": r["program"],
             "supporting_program": r["supporting_program"], "program_basis": ",".join(r["program_basis"]),
             "supporting_program_basis": ",".join(r["supporting_program_basis"]), "training_focus": "; ".join(r.get("training_focus") or []),
             "review_status": NOT_REVIEWED}
            for i in ids if (r := recommendations.get(int(i)))]
    return pd.DataFrame(rows, columns=PROGRAM_FILE_COLUMNS)
