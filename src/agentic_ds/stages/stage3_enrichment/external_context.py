"""Enrichment fase 2: konteks O*NET per pasangan departemen dan jabatan, dari kode di tabel padanan yang dikunci.

Kode mengisi tren, proyeksi, dan pendidikan lazim; agen memilih kompetensi, jabatan lanjutan, dan kategori pelatihan dengan kutipan
persis dari halaman. Pasangan yang halamannya gagal dibaca ditandai tidak tersedia dan tampil di HC1."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import pandas as pd

from agentic_ds.common import web_page as wp
from agentic_ds.common.agent_loop import run_agent_loop
from agentic_ds.common.llm import Tool
from agentic_ds.stages.stage3_enrichment import onet
from agentic_ds.stages.stage3_enrichment.enrichment import PAIR

TRAINING_TYPES = ("technical", "certification", "leadership", "sales_customer", "regulatory_compliance", "data_digital")
COMPETENCIES, NEXT_ROLES, TRAINING_MAX = (3, 5), (1, 3), len(TRAINING_TYPES)


def cached_fetch(cache_dir) -> Callable[[str], dict]:
    return lambda url: wp.fetch(url, onet.ALLOWED_DOMAINS, cache_dir=cache_dir)


def pair_key(department, job_role) -> str:
    return f"{department}|{job_role}"


def job_levels(df: pd.DataFrame) -> dict:
    """{(departemen, jabatan): [level terendah, tertinggi]} di perusahaan."""
    return {k: [int(g["JobLevel"].min()), int(g["JobLevel"].max())] for k, g in df.groupby(PAIR)}


# Tabel padanan yang dikunci
def save_matches(path, decisions: dict, decided_by: str) -> Path:
    """`decisions`: {(departemen, jabatan): kode} yang diputuskan manusia."""
    path = Path(path)
    body = {"decided_by": decided_by, "matches": [{"department": d, "job_role": r, "code": onet.normalize_code(c)} for (d, r), c in decisions.items()]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def load_matches(path, pairs) -> dict:
    """Tabel padanan terkunci: {(departemen, jabatan): kode}. ValueError bila ada pasangan data tanpa padanan, pasangan di luar data,
    atau kode tidak sah."""
    body = json.loads(Path(path).read_text(encoding="utf-8"))
    matches = {(m["department"], m["job_role"]): onet.normalize_code(m["code"]) for m in body["matches"]}
    missing, extra = sorted(set(pairs) - set(matches)), sorted(set(matches) - set(pairs))
    if missing or extra:
        raise ValueError(f"match table does not fit the data: missing {missing}, unknown {extra}")
    return matches


# Agen konteks
def top_education(parsed: dict):
    """Diisi kode, bukan agen: tingkat dengan persen tertinggi; bila halaman hanya mendaftar tingkat tanpa persentase, semua tingkat
    yang tercantum (tanpa urutan)."""
    rows = parsed["education"]
    if not rows:
        return None
    if all(e["percent"] is None for e in rows):
        return {"item": "; ".join(e["level"] for e in rows), "evidence": "listed without percentages: " + "; ".join(e["level"] for e in rows)}
    e = max((e for e in rows if e["percent"] is not None), key=lambda x: x["percent"])
    return {"item": e["level"], "evidence": f"{e['percent']}% responded: {e['level']}"}


def check_record(record: dict, parsed: dict, code: str) -> list[str]:
    """Masalah satu catatan konteks terhadap halaman yang dibaca: dipakai agen saat mencatat dan Validation saat memeriksa ulang."""
    text = onet.page_text(parsed)
    names = {k["name"] for k in [*parsed["knowledge"], *parsed["essential_skills"]]}
    related = {r["title"] for r in parsed["related_occupations"]}
    comps = [c["item"] for c in record.get("key_competencies") or []]
    roles = [r["item"] for r in record.get("typical_next_roles") or []]
    trainings = record.get("training_types") or []
    problems = []
    if record.get("occupation_code") != code:
        problems.append(f"occupation_code {record.get('occupation_code')!r} differs from the locked match {code!r}")
    if not COMPETENCIES[0] <= len(comps) <= COMPETENCIES[1] or len(set(comps)) != len(comps):
        problems.append(f"key_competencies: {COMPETENCIES[0]} to {COMPETENCIES[1]} different names")
    problems += [f"competency {c!r} is not a Knowledge or Essential Skills name on the page" for c in comps if c not in names]
    if not NEXT_ROLES[0] <= len(roles) <= NEXT_ROLES[1] or len(set(roles)) != len(roles):
        problems.append(f"typical_next_roles: {NEXT_ROLES[0]} to {NEXT_ROLES[1]} different titles")
    problems += [f"next role {r!r} is not a Related Occupations title on the page" for r in roles if r not in related]
    if not 1 <= len(trainings) <= TRAINING_MAX:
        problems.append(f"training_types: 1 to {TRAINING_MAX} items")
    seen = []
    for t in trainings:
        category, quote = (t.get("category"), t.get("evidence")) if isinstance(t, dict) else (None, None)
        if category not in TRAINING_TYPES:
            problems.append(f"training category {category!r} must be one of {list(TRAINING_TYPES)}")
        elif category in seen:
            problems.append(f"training category {category!r} given twice")
        seen.append(category)
        if not onet.quote_in_page(quote, text):
            problems.append(f"training evidence not found in one item of the page: {quote!r}")
    if record.get("market_trend") != parsed["market_trend"] or record.get("projected_growth") != parsed["projected_growth"]:
        problems.append("market_trend or projected_growth differs from the page")
    if record.get("typical_education") != top_education(parsed):
        problems.append("typical_education differs from the page")
    return problems


class ContextTools:
    """Alat agen konteks. Kode memilih halaman dari tabel padanan, mengisi tren dan pendidikan, dan memeriksa pilihan agen."""

    def __init__(self, matches: dict, levels: dict, fetch: Callable[[str], dict]):
        self.matches = {k: onet.normalize_code(v) for k, v in matches.items()}
        self.levels, self.fetch = levels, fetch
        self.pages, self.failed, self.records, self.unavailable, self.rejections = {}, {}, {}, {}, []
        self.summary = None

    def _key(self, department, job_role):
        key = (str(department), str(job_role))
        return key if key in self.matches else None

    def remaining(self):
        return [{"department": d, "job_role": r} for d, r in self.matches if (d, r) not in self.records and (d, r) not in self.unavailable]

    def list_pairs(self):
        return {"pairs": [{"department": d, "job_role": r, "occupation_code": c, "company_job_levels": self.levels[(d, r)]}
                          for (d, r), c in self.matches.items()]}

    def read_context_page(self, department, job_role):
        key = self._key(department, job_role)
        if key is None:
            return {"error": "unknown pair; use list_pairs"}
        code = self.matches[key]
        try:
            page = self.fetch(onet.summary_url(code))
        except wp.PageError as e:
            self.failed[key] = e.reason
            return {"error": f"page could not be read: {e.reason}; if it stays unavailable, call mark_unavailable"}
        p = onet.parse_summary(page["html"])
        if p["code"] != code or p["missing"]:
            self.failed[key] = f"incomplete page (missing: {p['missing']})"
            return {"error": self.failed[key] + "; call mark_unavailable"}
        self.failed.pop(key, None)
        self.pages[key] = {"parsed": p, "text": onet.page_text(p), "url": page["url"], "retrieved_date": page["retrieved_date"]}
        return {"occupation_code": code, "title": p["title"], "company_job_levels": self.levels[key], "tasks": p["tasks"][:8],
                "knowledge": [k["name"] for k in p["knowledge"]], "essential_skills": [k["name"] for k in p["essential_skills"]],
                "job_zone": p["job_zone"], "related_occupations": [r["title"] for r in p["related_occupations"]],
                "filled_by_code": {"market_trend": p["market_trend"], "projected_growth": p["projected_growth"], "typical_education": top_education(p)}}

    def record_context(self, department, job_role, key_competencies, typical_next_roles, training_types):
        key = self._key(department, job_role)
        if key is None:
            return self._reject((department, job_role), ["unknown pair; use list_pairs"])
        if key not in self.pages:
            return self._reject(key, ["read_context_page for this pair first"])
        page, p = self.pages[key], self.pages[key]["parsed"]
        names = {k["name"]: f"{k['name']} — {k['description']}" for k in [*p["knowledge"], *p["essential_skills"]]}
        related = {r["title"]: f"Related occupation {r['code']}: {r['title']}" for r in p["related_occupations"]}
        comps, roles, trainings = (x if isinstance(x, list) else [x] for x in (key_competencies, typical_next_roles, training_types))
        record = {"department": key[0], "job_role": key[1], "occupation_code": self.matches[key], "occupation_title": p["title"],
                  "key_competencies": [{"item": c, "evidence": names.get(c)} for c in comps],
                  "typical_next_roles": [{"item": r, "evidence": related.get(r)} for r in roles],
                  "training_types": [{"category": t.get("category"), "evidence": t.get("evidence")} if isinstance(t, dict) else t for t in trainings],
                  "typical_education": top_education(p), "market_trend": p["market_trend"],
                  "projected_growth": p["projected_growth"], "projection_period": p["projection_period"],
                  "source_url": page["url"], "retrieved_date": page["retrieved_date"], "retrieval_path": "direct",
                  "attribution": onet.ATTRIBUTION}
        problems = check_record(record, p, self.matches[key])
        if problems:
            return self._reject(key, problems)
        self.records[key] = record
        return {"accepted": True, "remaining": self.remaining()}

    def mark_unavailable(self, department, job_role):
        key = self._key(department, job_role)
        if key is None or key not in self.failed:
            return self._reject((department, job_role), ["mark_unavailable only after read_context_page failed for this pair"])
        self.unavailable[key] = {"department": key[0], "job_role": key[1], "occupation_code": self.matches[key], "reason": self.failed[key]}
        return {"accepted": True, "remaining": self.remaining()}

    def _reject(self, key, problems):
        self.rejections.append({"pair": list(key), "problems": problems})
        return {"accepted": False, "problems": problems}

    def status(self):
        return {"recorded": len(self.records), "unavailable": len(self.unavailable), "remaining": self.remaining(), "rejected": len(self.rejections)}

    def finish(self, summary):
        if self.remaining():
            return {"finished": False, "problems": ["record or mark every pair before finish"], "remaining": self.remaining()}
        self.summary = str(summary or "").strip()
        return {"finished": True}

    def done(self):
        return self.summary is not None


def context_tools(t: ContextTools) -> list[Tool]:
    s = lambda props, req: {"type": "object", "properties": props, "required": req}
    pair = {"department": {"type": "string"}, "job_role": {"type": "string"}}
    training = {"type": "array", "items": {"type": "object", "properties": {"category": {"type": "string", "enum": list(TRAINING_TYPES)},
                                                                            "evidence": {"type": "string"}}, "required": ["category", "evidence"]}}
    return [Tool("list_pairs", "The 11 department-job pairs with their locked O*NET code and company job level range.", s({}, []), t.list_pairs),
            Tool("read_context_page", "Read the O*NET page of one pair (the code is fixed by the locked match table). Market trend and education are filled by code.",
                 s(pair, ["department", "job_role"]), t.read_context_page),
            Tool("record_context", "Record the context of one pair: 3-5 competency names from the page's Knowledge or Essential Skills, 1-3 next roles from the page's "
                 "Related Occupations (fit the company job level range), and training categories each with a verbatim quote from one item of the page.",
                 s({**pair, "key_competencies": {"type": "array", "items": {"type": "string"}}, "typical_next_roles": {"type": "array", "items": {"type": "string"}},
                    "training_types": training}, ["department", "job_role", "key_competencies", "typical_next_roles", "training_types"]), t.record_context),
            Tool("mark_unavailable", "Mark a pair whose page could not be read (only after read_context_page failed).", s(pair, ["department", "job_role"]), t.mark_unavailable),
            Tool("status", "Pairs recorded, unavailable, remaining, and rejected submissions.", s({}, []), t.status),
            Tool("finish", "End after every pair is recorded or marked unavailable; short summary in Indonesian.", s({"summary": {"type": "string"}}, ["summary"]), t.finish)]


CONTEXT_SYSTEM = """You are the external-context step of the Enrichment Agent for an HR dataset (IBM HR, fictional company).
For each of the 11 department-job pairs, read its O*NET page (the occupation code is fixed) and record: the 3-5 competencies most relevant to this job in this company,
1-3 next roles a person in this job typically moves to (prefer roles that fit above the company job level range), and the training categories the page supports, each with a verbatim quote.
Choose only from what the page shows. Do not add knowledge from outside the page. Market trend and education are filled by code; do not restate them.
If a page cannot be read, call mark_unavailable for that pair. A human reviews every record at HC1."""
CONTEXT_GOAL = "Record the external context for every one of the 11 pairs (or mark it unavailable), then call finish."


def run_context(name: str, matches: dict, levels: dict, client, out_dir, fetch: Callable[[str], dict], max_steps: int = 60,
                pause: float = 4.0, sleep=None, correction: str | None = None):
    """Mengembalikan (alat, meta). `correction`: catatan koreksi manusia dari HC1 putaran sebelumnya, ditambahkan ke tujuan agen."""
    t = ContextTools(matches, levels, fetch)
    goal = CONTEXT_GOAL + ("\n\n" + correction if correction else "")
    meta = run_agent_loop(name=name, client=client, tools=context_tools(t), system=CONTEXT_SYSTEM, goal=goal, is_done=t.done,
                          out_dir=Path(out_dir), max_steps=max_steps, pause=pause, sleep=sleep)
    return t, meta


def context_table(t: ContextTools) -> dict:
    """Isi berkas konteks untuk Validation, HC1, dan penguncian: catatan per pasangan dan pasangan yang tidak tersedia."""
    return {"records": list(t.records.values()), "unavailable": list(t.unavailable.values()), "attribution": onet.ATTRIBUTION}
