"""Tahap 6, fase Retention: agen program retensi per karyawan Cluster B dan C dengan skor risiko tertinggi.

Katalog tertutup dan aturan sinyal: HC1-028 sampai HC1-035. Satu program utama dan paling banyak satu pendamping, diperiksa kode;
hasilnya ditinjau di HC2, bukan fitur model. Model tidak pernah melihat `Attrition`."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from agentic_ds.common import recommendation_checks as rc
from agentic_ds.common.agent_loop import run_agent_loop
from agentic_ds.common.llm import Tool
from agentic_ds.stages.stage3_enrichment import enrichment

ID, LABEL = enrichment.ID, enrichment.LABEL
PROGRAM_COLUMNS = enrichment.PROGRAM_COLUMNS
BASIS_COLUMNS = ["main_program_basis", "supporting_program_basis"]
FOCUS_COLUMN = "retention_focus"
HIGH_RISK = ("B", "C")
NOT_REVIEWED = "not_reviewed"
PROGRAMS = {
    # PercentSalaryHike bukan sinyal: kenaikan >= 20% selalu untuk kinerja 4, jadi "kenaikan rendah" hanya menandai kinerja rendah
    # (keputusan peneliti 2026-12-05, tinjauan isi R2 C1); kolom ini juga dikeluarkan dari bukti sel Retention.
    "transparent_compensation": {"title": "Total compensation transparency", "columns": ["MonthlyIncome", "StockOptionLevel"],
                                 "source": "SHRM 2022 (inadequate compensation); MYOB 2026"},
    "individual_flexible_work": {"title": "Individualised flexible work arrangement", "columns": ["work_flexibility_index", "WorkLifeBalance", "DistanceFromHome"],
                                 "source": "SHRM 2022 (lack of workplace flexibility); MYOB 2026"},
    "workload_review": {"title": "Workload review", "columns": ["OverTime", "BusinessTravel", "WorkLifeBalance"],
                        "source": "SHRM 2022 (unsustainable work expectations)"},
    "manager_strengthening": {"title": "Direct manager leadership strengthening", "columns": ["YearsWithCurrManager", "RelationshipSatisfaction"],
                              "source": "SHRM 2022 (uncaring and uninspiring leaders); MYOB 2026"},
    "achievement_recognition": {"title": "Achievement recognition", "columns": ["performance_achievement_index"], "source": "MYOB 2026",
                                "supporting_only": True},
    "culture_strengthening": {"title": "Work culture strengthening", "columns": ["EnvironmentSatisfaction", "JobSatisfaction"], "source": "MYOB 2026"},
}
NO_PROGRAM = "none"
# Tuas: tindakan konkret per kolom pendukung program. Hanya boleh disebut bila kolomnya bersinyal untuk karyawan itu,
# dengan frasa persis seperti di sini.
LEVERS = {
    "transparent_compensation": {"MonthlyIncome": "tinjau gaji terhadap median level", "StockOptionLevel": "tawarkan opsi saham"},
    "individual_flexible_work": {"work_flexibility_index": "atur jadwal kerja fleksibel", "WorkLifeBalance": "atur keseimbangan kerja-hidup",
                                 "DistanceFromHome": "kerja jarak jauh sebagian"},
    "workload_review": {"OverTime": "kurangi lembur", "BusinessTravel": "kurangi perjalanan dinas", "WorkLifeBalance": "tinjau beban kerja harian"},
    "manager_strengthening": {"YearsWithCurrManager": "pendampingan masa transisi manajer",
                              "RelationshipSatisfaction": "perbaiki hubungan kerja dengan manajer"},
    "achievement_recognition": {"performance_achievement_index": "beri pengakuan prestasi"},
    "culture_strengthening": {"EnvironmentSatisfaction": "perbaiki lingkungan kerja", "JobSatisfaction": "tinjau kepuasan kerja"},
}
assert all(set(LEVERS[p]) == set(PROGRAMS[p]["columns"]) for p in PROGRAMS) and set(LEVERS) == set(PROGRAMS)
CONTEXT_COLUMNS = ["JobRole", "JobLevel", "career_phase", "performance_achievement_index", "work_flexibility_index"]
PROFILE_COLUMNS = list(dict.fromkeys(CONTEXT_COLUMNS + [c for p in PROGRAMS.values() for c in p["columns"]]))
PROGRAM_FORBIDDEN = [LABEL, *enrichment.SENSITIVE, *enrichment.UNSOURCED_COLUMNS, "PerformanceRating", "JobInvolvement"]   # dua terakhir hanya lewat indeks kinerja
assert not set(PROFILE_COLUMNS) & set(PROGRAM_FORBIDDEN)
REQUIRED_COLUMNS = [ID, "PerformanceRating", "JobInvolvement", "WorkLifeBalance", "OverTime", "BusinessTravel", "JobRole", "JobLevel", "career_phase",
                    "MonthlyIncome", "StockOptionLevel", "DistanceFromHome", "YearsWithCurrManager", "RelationshipSatisfaction",
                    "EnvironmentSatisfaction", "JobSatisfaction"]
# Alasan ditulis dalam bahasa Indonesia, jadi daftar ini memuat kata Indonesia dan Inggris.
FORBIDDEN_TERMS = re.compile(r"\b(attrition|gender|age|usia|marital|menikah|keluar|resign\w*|turnover|benchmark|menyebabkan|disebabkan|penyebab)\b", re.I)
BLOCK_SIZE = 30
# Proksi bahasa alasan, bukan deteksi bahasa: ditolak bila kata tugas Inggris >= 3 dan lebih banyak dari kata tugas Indonesia.
ENGLISH_WORDS = {"the", "and", "of", "is", "are", "has", "have", "with", "both", "showing", "indicating", "which", "this", "that", "to", "for", "due",
                 "employee", "employees", "problem", "problems", "signal", "because", "their", "his", "her", "be", "needs", "need", "suggests", "shows"}
INDONESIAN_WORDS = {"dan", "yang", "karena", "dengan", "untuk", "sehingga", "perlu", "juga", "menunjukkan", "rendah", "tinggi", "kerja", "karyawan",
                    "bernilai", "menandakan", "mendukung", "atau", "di", "pada", "ini", "dari", "beban", "sangat", "jarak", "rumah"}
ENGLISH_MINIMUM = 3


def english_words(text: str) -> list[str]:
    """Kata tugas Inggris di teks bila teks itu tampak berbahasa Inggris (lihat aturan di atas), selain itu daftar kosong."""
    words = re.findall(r"[a-z]+", str(text).lower())
    english = [w for w in words if w in ENGLISH_WORDS]
    return english if len(english) >= ENGLISH_MINIMUM and len(english) > sum(w in INDONESIAN_WORDS for w in words) else []


@dataclass
class ProgramConfig:
    """Buat dengan `prepare_program_config`. `frame` ber-index EmployeeNumber dan sudah memuat dua indeks."""
    frame: pd.DataFrame
    thresholds: dict
    median_pay_by_level: dict


def prepare_program_config(frame: pd.DataFrame) -> ProgramConfig:
    """`frame`: tabel karyawan dari graf atau data terkunci. `Attrition` boleh ada tetapi tidak pernah dibaca alat atau pemeriksa."""
    missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    if not frame[ID].is_unique:
        raise ValueError("EmployeeNumber is not unique")
    d = frame if set(enrichment.INDEX_COLUMNS) <= set(frame.columns) else frame.assign(
        performance_achievement_index=frame.apply(enrichment.performance_index, axis=1),
        work_flexibility_index=frame.apply(enrichment.flexibility_index, axis=1))
    th = {"DistanceFromHome": d.DistanceFromHome.quantile(.75)}
    return ProgramConfig(frame=d.set_index(ID, drop=False), thresholds=th, median_pay_by_level=d.groupby("JobLevel").MonthlyIncome.median().to_dict())


def signals(k: ProgramConfig, r) -> dict:
    """Kolom -> True bila nilainya menandai masalah yang relevan dengan program terkait."""
    th = k.thresholds
    return {
        "MonthlyIncome": bool(r["MonthlyIncome"] < k.median_pay_by_level[r["JobLevel"]]),
        "StockOptionLevel": bool(r["StockOptionLevel"] == 0),
        "work_flexibility_index": bool(r["work_flexibility_index"] == "low"),
        "WorkLifeBalance": bool(r["WorkLifeBalance"] <= 2),
        "DistanceFromHome": bool(r["DistanceFromHome"] >= th["DistanceFromHome"]),
        "OverTime": bool(r["OverTime"] == "Yes"),
        "BusinessTravel": bool(r["BusinessTravel"] == "Travel_Frequently"),
        "YearsWithCurrManager": bool(r["YearsWithCurrManager"] == 0),
        "RelationshipSatisfaction": bool(r["RelationshipSatisfaction"] <= 2),
        "performance_achievement_index": bool(r["performance_achievement_index"] == "high"),
        "EnvironmentSatisfaction": bool(r["EnvironmentSatisfaction"] <= 2),
        "JobSatisfaction": bool(r["JobSatisfaction"] <= 2),
    }


def supported_programs(k: ProgramConfig, r) -> dict:
    """Program -> kolom pendukungnya yang bersinyal untuk karyawan ini (hanya program dengan paling sedikit satu sinyal)."""
    s = signals(k, r)
    return {pid: [c for c in p["columns"] if s[c]] for pid, p in PROGRAMS.items() if any(s[c] for c in p["columns"])}


def levers_for(program, columns) -> list[str]:
    """Frasa tuas program untuk kolom yang diberikan (urutan kolom katalog)."""
    return [LEVERS[program][c] for c in PROGRAMS[program]["columns"] if c in columns] if program in LEVERS else []


def mentioned_levers(text: str) -> list[str]:
    """Semua frasa tuas katalog yang muncul di teks (huruf besar/kecil bebas); tiap frasa hanya sekali di katalog."""
    low = str(text).lower()
    return [phrase for p in LEVERS.values() for phrase in p.values() if phrase in low]


def employee_profile(k: ProgramConfig, number) -> dict:
    r = k.frame.loc[int(number)]
    return {ID: int(number), **{c: (r[c].item() if hasattr(r[c], "item") else r[c]) for c in PROFILE_COLUMNS}}


def _numbers(text) -> set:
    return {t.replace(",", ".") for t in re.findall(r"\d+(?:[.,]\d+)?", str(text))}


def _mentions(column: str, text: str) -> bool:
    return re.search(rf"\b{re.escape(column)}\b", text) is not None


def select_employees(risk: pd.DataFrame, n) -> list[int]:
    """EmployeeNumber Cluster B dan C, paling banyak `n`, dalam urutan `risk` agar yang berisiko tertinggi diproses lebih dulu."""
    n = int(n)
    if n < 1:
        raise ValueError("n must be at least 1")
    return [int(i) for i in risk.loc[risk["cluster"].isin(HIGH_RISK), ID].head(n)]


class ProgramTools:
    def __init__(self, k: ProgramConfig, batch_ids):
        self.k = k
        self.batch = {int(i) for i in batch_ids}
        self.viewed, self.recommendations = {}, {}
        self.guardrail_rejections, self.checker_rejections = [], []
        self.summary = None

    def list_programs(self):
        return {"programs": [{"id": pid, "title": p["title"], "supporting_columns": p["columns"], "levers": LEVERS[pid],
                              "role": "supporting_only" if p.get("supporting_only") else "main"} for pid, p in PROGRAMS.items()],
                NO_PROGRAM: f"choose '{NO_PROGRAM}' ONLY when no main program is supported by the employee's data"}

    def view_profile(self, employee_number):
        try:
            n = int(employee_number)
        except (TypeError, ValueError):
            return {"error": "employee_number must be an integer"}
        if n not in self.batch:
            self.guardrail_rejections.append({"tool": "view_profile", "subject": n, "reason": "outside the batch"})
            return {"error": f"GUARDRAIL: employee {n} is not in this batch"}
        self.viewed[n] = employee_profile(self.k, n)
        supported = supported_programs(self.k, self.k.frame.loc[n])
        return {**self.viewed[n], "levers": {p: levers_for(p, cols) for p, cols in supported.items()}}

    def _reject(self, n, problems):
        self.checker_rejections.append({"subject": n, "problems": problems})
        return {"accepted": False, "problems": problems}

    def record_recommendation(self, employee_number, program, reason, evidence_columns, supporting_program=None):
        try:
            n = int(employee_number)
        except (TypeError, ValueError):
            return {"accepted": False, "problems": ["employee_number must be an integer"]}
        if n not in self.viewed:
            return self._reject(n, ["GUARDRAIL: call view_profile for this employee first"])
        if n in self.recommendations:
            return {"accepted": False, "problems": [f"employee {n} is already recorded; move on to another employee"]}
        supported = supported_programs(self.k, self.k.frame.loc[n])
        main = {p: v for p, v in supported.items() if not PROGRAMS[p].get("supporting_only")}
        evidence = evidence_columns if isinstance(evidence_columns, list) else []
        reason = rc.unescape_text(str(reason or ""))
        m = []
        if program != NO_PROGRAM and program not in PROGRAMS:
            m.append(f"program '{program}' is not in the catalogue")
        elif program == NO_PROGRAM:
            if main:
                m.append(f"a main program is still supported by this employee's data; choose one instead of {NO_PROGRAM}")
        else:
            if PROGRAMS[program].get("supporting_only"):
                m.append(f"program '{program}' may only be a supporting_program, not the main program")
            if program not in supported:
                m.append(f"program '{program}' is not supported by this employee's data (none of its columns signals a problem)")
            if not evidence:
                m.append("evidence_columns is required")
            for c in evidence:
                if c not in PROFILE_COLUMNS:
                    m.append(f"GUARDRAIL: column '{c}' is not allowed")
                    self.guardrail_rejections.append({"tool": "record_recommendation", "subject": n, "reason": f"column {c}"})
                elif c not in PROGRAMS[program]["columns"]:
                    m.append(f"column '{c}' is not a supporting column of program '{program}'")
                elif program in supported and c not in supported[program]:
                    m.append(f"column '{c}' is not a signal for this employee; signalling columns for this program: {supported[program]}")
            if program in supported and evidence and not set(evidence) & set(supported[program]):
                m.append(f"evidence_columns contains no signalling column for this employee ({supported[program]})")
            for c in evidence:
                if c in PROFILE_COLUMNS and c not in reason:
                    m.append(f"reason does not mention evidence column '{c}'")
        supporting = supporting_program if supporting_program not in (None, "") else None
        if supporting is not None:
            if supporting not in PROGRAMS:
                m.append(f"supporting_program '{supporting}' is not in the catalogue")
            elif supporting == program:
                m.append("supporting_program must differ from the main program")
            elif supporting not in supported:
                m.append(f"supporting_program '{supporting}' is not supported by this employee's data")
            else:
                own = [c for c in supported[supporting] if c not in evidence]
                if not own:
                    m.append(f"supporting_program '{supporting}' has no signal of its own: all its signalling columns are already main evidence_columns")
                elif not any(_mentions(c, reason) for c in own):
                    m.append(f"reason must mention a signal of the supporting_program that is not a main evidence column: {own}")
        candidates = [p for p in supported if p != program and any(c not in evidence for c in supported[p])]
        main_candidates = [p for p in candidates if not PROGRAMS[p].get("supporting_only")]
        # achievement_recognition bertumpu pada kekuatan, bukan masalah: hanya bila tak ada kandidat lain dan tidak pernah membuat pendamping wajib
        if supporting in PROGRAMS and PROGRAMS[supporting].get("supporting_only") and supporting in supported and main_candidates:
            m.append(f"supporting_program '{supporting}' is used only when no other supporting program fits; choose one of: {main_candidates}")
        if supporting is None and program in PROGRAMS and len(main) >= 2 and main_candidates:
            m.append(f"supporting_program is required because {len(main)} main programs are signalled; choose one of: {main_candidates} "
                     "(it needs its own signal outside the main evidence_columns, mentioned in reason)")
        if program in PROGRAMS:
            allowed = set(supported.get(program, [])) | set(supported.get(supporting, []) if supporting in PROGRAMS else [])
            for c in sorted({c for p in PROGRAMS.values() for c in p["columns"]} - allowed):
                if _mentions(c, reason):
                    m.append(f"reason mentions column '{c}', which is not a signal for this employee; mention only signalling columns")
        named, focus = mentioned_levers(reason), []
        if program in PROGRAMS:
            own_support = [c for c in supported.get(supporting, []) if c not in evidence] if supporting in PROGRAMS else []
            main_levers, allowed_levers = levers_for(program, evidence), levers_for(program, evidence) + levers_for(supporting, own_support)
            if main_levers and not set(named) & set(main_levers):
                m.append(f"reason must name at least one lever of the main program for its evidence columns, written exactly: {main_levers}")
            for phrase in named:
                if phrase not in allowed_levers:
                    m.append(f"reason names lever '{phrase}', which is not a lever for this employee's signals; allowed: {allowed_levers}")
            focus = [phrase for phrase in allowed_levers if phrase in named]                           # tuas program utama lebih dulu
        if len(reason) > rc.TEXT_LIMITS["program_reason"] or len(reason.strip()) < 15:
            m.append(f"reason must be 15 to {rc.TEXT_LIMITS['program_reason']} characters; shorten the wording, keep every evidence column and lever")
        english = english_words(reason)
        if english:
            m.append(f"reason must be written in Indonesian (English words: {', '.join(sorted(set(english)))}); keep column names and values as they are")
        if FORBIDDEN_TERMS.search(reason):
            m.append("reason contains a forbidden term (forbidden column, causal claim, or reference to the employee leaving)")
            self.guardrail_rejections.append({"tool": "record_recommendation", "subject": n, "reason": "forbidden term"})
        valid_numbers = {str(v).replace(",", ".") for v in self.viewed[n].values() if isinstance(v, (int, float))}
        for x in sorted(_numbers(reason) - valid_numbers):
            m.append(f"number {x} is not in this employee's profile")
        if m:
            return self._reject(n, m)
        own = [c for c in supported.get(supporting, []) if c not in evidence]
        basis = lambda cols: "; ".join(f"{c} = {self.viewed[n][c]}" for c in cols) or None
        self.recommendations[n] = {"program": program, "supporting_program": supporting, "reason": reason, "evidence_columns": evidence,
                                   "review_status": NOT_REVIEWED, "main_program_basis": basis(evidence), "supporting_program_basis": basis(own),
                                   FOCUS_COLUMN: "; ".join(focus) or None}
        return {"accepted": True, "employee_number": n, "program": program}

    def status(self):
        return {"batch": len(self.batch), "viewed": len(self.viewed), "recorded": len(self.recommendations),
                "not_recorded": sorted(self.batch - set(self.recommendations)),
                "guardrail_rejections": len(self.guardrail_rejections), "checker_rejections": len(self.checker_rejections)}

    def finish(self, summary):
        self.summary = str(summary)
        return {"finished": True, "recorded": len(self.recommendations), "not_recorded": sorted(self.batch - set(self.recommendations))}


def _str(description):
    return {"type": "string", "description": description}


def program_tools(t: ProgramTools) -> list[Tool]:
    return [
        Tool("list_programs", "Closed catalogue of retention programs with their supporting columns.", {}, t.list_programs),
        Tool("view_profile", "Profile of one employee in the batch (allowed columns only, including two rule-based indices).",
             {"type": "object", "properties": {"employee_number": {"type": "integer", "description": "EmployeeNumber from the task list"}},
              "required": ["employee_number"]}, t.view_profile),
        Tool("record_recommendation",
             "Record ONE program for one employee. Rejected (with a list of problems) if the profile was not viewed, supporting_program is "
             "empty although two or more main programs are signalled, the supporting program has no signal of its own or is not mentioned "
             "in reason, reason names no lever of the main program for its evidence columns or names a lever whose column is not a signal, "
             "the program is outside the catalogue or not supported by the data, a supporting_only program is used as the main "
             "program, evidence_columns or reason contain a column that is not a signal for this employee, reason does not mention the "
             "evidence columns, a number is not in the profile, or a forbidden term appears. Fix the problems and submit again.",
             {"type": "object", "properties": {
                 "employee_number": {"type": "integer"},
                 "program": _str(f"program id from list_programs, or {NO_PROGRAM}"),
                 "reason": _str(f"1-2 sentences in Indonesian, 15 to {rc.TEXT_LIMITS['program_reason']} characters; name each evidence column and its value from the profile, "
                                "and at least one lever of the main program from view_profile.levers, written exactly"),
                 "evidence_columns": {"type": "array", "items": {"type": "string"},
                                      "description": "supporting columns used as evidence; only columns that signal a problem for this employee"},
                 "supporting_program": _str("ONE other program supported by the data, different from the main program; REQUIRED when two or more "
                                            "main programs are signalled and another main program has its own signal; it needs a signal outside the "
                                            "main evidence_columns and reason must mention it; achievement_recognition may only appear here, only "
                                            "when no other supporting program fits, and is never required")},
              "required": ["employee_number", "program", "reason", "evidence_columns"]}, t.record_recommendation),
        Tool("status", "How many employees are recorded and who is not yet recorded.", {}, t.status),
        Tool("finish", "End with a summary: employees recorded, submissions rejected, and limits of the evidence.",
             {"type": "object", "properties": {"summary": _str("final summary")}, "required": ["summary"]}, t.finish),
    ]


PROGRAM_SYSTEM = f"""You are the Retention phase of the Analytics Agent, choosing retention programs for high-risk employees (Cluster B and C). You do NOT compute anything: you choose tools and arguments; code provides profiles and enforces guardrails.
Rules:
- Choose ONE program per employee ONLY from list_programs, based on that employee's profile (especially performance_achievement_index, work_flexibility_index, and the programs' supporting columns).
- reason: 1-2 sentences written in Indonesian, because HR staff read it. Name each evidence column and its value exactly as in the profile. Do not mention numbers that are not in the profile, do not claim causes, and do not mention columns or matters outside the profile.
- Only main programs may be the program; a supporting_only program (achievement_recognition) may only be the supporting_program. supporting_program (one other program supported by the data, different from the main one) is REQUIRED when the employee has two or more signalled main programs and another main program has its own signal; choose the most relevant. achievement_recognition rests on a strength (high performance), not a problem: use it only when no other supporting program fits, and it may be left empty. The supporting program needs its own signal that is NOT a main evidence column, and reason must mention that signal and its value (do not count the same signal twice).
- Each program needs its content: reason must name at least one lever of the main program (the concrete action, from view_profile.levers, written exactly as given) for its evidence columns; it may also name the lever of the supporting program for its own signal. Never name a lever that is not listed for that employee.
- evidence_columns and reason may only contain columns that signal a PROBLEM for that employee (e.g. a high satisfaction score or rare travel is not a problem signal). If rejected because a column is not a signal, use another column.
- Choose {NO_PROGRAM} ONLY when no main program is supported by the employee's data.
- You may call several tools at once when they do not depend on each other. Do not repeat a tool with the same arguments without a change. When record_recommendation is rejected, read the problems, fix them, and submit again.
- End with finish(summary)."""


def program_goal(ids) -> str:
    return ("Give a retention program recommendation for EVERY employee below (EmployeeNumber): " + ", ".join(str(i) for i in sorted(ids)) +
            ".\nOrder of work: list_programs once; for each employee view_profile then record_recommendation. When all are recorded, call finish.")


def run_program_agent(name, ids, config: ProgramConfig, client, out_dir, max_steps=40, tool_limit=6):
    """Satu blok karyawan. Mengembalikan (alat, meta)."""
    t = ProgramTools(config, ids)
    meta = run_agent_loop(name=name, client=client, tools=program_tools(t), system=PROGRAM_SYSTEM, goal=program_goal(ids),
                          is_done=lambda: t.summary is not None, out_dir=out_dir, max_steps=max_steps, tool_limit=tool_limit, history_window=40)
    return t, meta


def run_program_blocks(name, ids, config: ProgramConfig, client_factory, out_dir, token_total_limit=2_200_000, block_size=BLOCK_SIZE,
                       max_steps=40, tool_limit=6) -> dict:
    """Memproses karyawan per blok; tiap blok disimpan agar putaran yang terputus dapat dilanjutkan. Berhenti sebelum blok
    berikutnya bila total token melewati `token_total_limit`."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ids = list(ids)
    blocks = [ids[i:i + block_size] for i in range(0, len(ids), block_size)]
    merged, metas, tokens, status, checker, guardrail = {}, [], 0, "finished", 0, 0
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
            t, m = run_program_agent(block_name, block, config, client_factory(block, block_name), out, max_steps=max_steps, tool_limit=tool_limit)
            d = {"meta": {**m, "block": k, "n": len(block)}, "block_ids": block, "recommendations": {str(i): v for i, v in t.recommendations.items()},
                 "guardrail_rejections": t.guardrail_rejections, "checker_rejections": t.checker_rejections, "agent_summary": t.summary}
            f.write_text(json.dumps(d, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
            metas.append(d["meta"])
        merged.update(d["recommendations"])
        tokens += d["meta"].get("tokens", 0)
        checker += len(d["checker_rejections"])
        guardrail += len(d["guardrail_rejections"])
        if d["meta"]["status"] != "finished" and status == "finished":
            status = d["meta"]["status"]
    return {"status": status, "recommendations": merged, "blocks": metas, "tokens": tokens, "checker_rejections": checker,
            "guardrail_rejections": guardrail}


def recommendations_frame(recommendations: dict) -> pd.DataFrame:
    """{EmployeeNumber: rekomendasi} -> tabel program per karyawan (urutan masukan); evidence_columns dipisah koma."""
    rows = [{ID: int(n), "recommended_retention_program": r["program"], "supporting_program": r["supporting_program"],
             "program_reason": r["reason"], "evidence_columns": ",".join(r["evidence_columns"]), "review_status": r["review_status"],
             **{c: r.get(c) for c in [*BASIS_COLUMNS, FOCUS_COLUMN]}}
            for n, r in recommendations.items()]
    return pd.DataFrame(rows, columns=[ID, *PROGRAM_COLUMNS, *BASIS_COLUMNS, FOCUS_COLUMN])
