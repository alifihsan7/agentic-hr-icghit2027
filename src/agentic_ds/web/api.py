"""API web (FastAPI) untuk orkestrator, hanya lokal (127.0.0.1, tanpa login).

Jawaban gerbang diperiksa dengan pemeriksa yang sama dengan orkestrator, jadi jawaban tidak sah ditolak (422) sebelum dikirim."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Optional

from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from agentic_ds import config
from agentic_ds.common.human_cooperate import DECISION_LABELS, DECISIONS, REASON_REQUIRED, DecisionLog
from agentic_ds.common.recommendation_checks import GENERAL_LIMITS
from agentic_ds.orchestrator import agents as ag
from agentic_ds.orchestrator import decision_support as ds
from agentic_ds.orchestrator import lock as lk
from agentic_ds.orchestrator import questions as qs
from agentic_ds.orchestrator.feedback import build_feedback
from agentic_ds.orchestrator.gates import PASSING, cost_check, hc_check
from agentic_ds.orchestrator.graph import hc1_review, input_problems
from agentic_ds.orchestrator.insight import CIRCULAR_NOTE, build_insight, review_data
from agentic_ds.stages.stage3_enrichment.enrichment import CAREER_PHASES
from agentic_ds.stages.stage6_analytics.retention_programs import PROGRAMS
from agentic_ds.stages.stage6_analytics.analytics import phase_result
from agentic_ds.stages.stage6_analytics.retention import CLUSTERS
from agentic_ds.web import labels
from agentic_ds.web import preset as form_preset
from agentic_ds.web import runs as rn
from agentic_ds.web.views import STEPS, TEMPLATES, build_entry, memory_templates, step_states, to_json

LOCK_STATUS = {lk.MATCH: "cocok", lk.HASH_MISMATCH: "hash berbeda", lk.MISSING: "tidak ada"}
PREVIEW_ROWS = 15
ALLOWED_HOSTS = ["127.0.0.1", "localhost"]


def start_problems(manager: rn.RunManager, values: dict) -> list[str]:
    """Masalah form mulai: masukan orkestrator, folder keluaran, catatan HC, dan penyedia model."""
    problems = input_problems(values) + ([] if values.get("output_dir") else ["output folder is empty"])
    problems += [] if values.get("hc_log") else ["Human Cooperate log path is empty"]
    provider = manager.provider_problem(list(values.get("agents") or []))
    return problems + ([provider] if provider else [])


def program_catalog() -> list[dict]:
    """Katalog program retensi untuk tampilan: id, nama, tindakan, kolom dasar, sumber, dan apakah hanya pendamping."""
    return [{"id": pid, "name": labels.PROGRAM_LABELS[pid][0], "action": labels.PROGRAM_LABELS[pid][1], "columns": p["columns"],
             "source": p["source"], "supporting_only": bool(p.get("supporting_only"))} for pid, p in PROGRAMS.items()]


def answer_problem(gate: dict, answer: dict, values: Optional[dict] = None) -> Optional[str]:
    """Pemeriksa gerbang yang sama dengan orkestrator; None bila jawaban sah. `values`: state alur, untuk revisi yang dipilih di HC2."""
    if gate["point"] == "cost":
        sizes = sorted(ag.SIZE_OF[i["agent"]] for i in gate["plan"] if "size" in i)
        return cost_check([i["agent"] for i in gate["plan"]], sizes)(answer)
    names = [f["name"] for f in gate.get("feature_proposals") or []]
    revision_check = (lambda ids: qs.revision_problem(values, ids)) if gate["point"] == "HC2" and values is not None else None
    pairs = [f"{r['department']}|{r['job_role']}" for r in (gate.get("context") or {}).get("records") or []]
    rework_allowed = any(o["decision"] == "rework" and o["available"] for o in gate.get("options") or [])   # sama dengan yang ditawarkan gerbang
    return hc_check(gate["point"], names, revision_check, context_pairs=pairs, rework_allowed=rework_allowed, phases=gate.get("phases") or ())(answer)


def create_app(client_factory: Optional[Callable] = None, static_dir: Optional[Path] = None) -> FastAPI:
    """`client_factory`: klien model palsu untuk uji; `static_dir`: hasil build frontend (dilayani di /)."""
    app = FastAPI(title="Agentic DS · HR Analytics", docs_url="/api/docs", openapi_url="/api/openapi.json")
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=ALLOWED_HOSTS)    # tolak DNS rebinding: situs lain yang menunjuk ke 127.0.0.1
    manager = rn.RunManager(client_factory)
    app.state.manager = manager

    def run_state(output_dir: str, thread: str) -> dict:
        record = rn.find_run(output_dir, thread)
        if record is None:
            raise HTTPException(404, f"alur {thread} tidak ada di {output_dir}")
        values, gate, next_nodes = manager.snapshot(output_dir, thread)
        busy = manager.running(thread)
        if busy:
            gate = None                                                   # checkpoint masih menunjuk gerbang lama selama tahap berjalan
        worker = manager.workers.get(thread) or {}
        states = step_states(values, gate, next_nodes)
        status = values.get("status")
        return {"thread": thread, "output_dir": output_dir, "run_folder": str(rn.run_folder(output_dir, thread)), "record": record,
                "values": to_json(values), "gate": to_json(gate), "next": list(next_nodes), "running": busy, "asking": thread in manager.asking,
                "started": worker.get("started"), "error": None if busy else worker.get("error"),
                "can_retry": not busy and gate is None and bool(next_nodes),
                "model_calls": rn.model_calls(output_dir, thread), "found": bool(values) or busy,
                "status_text": labels.status_label(status) if status else None,
                "steps": [{"node": n, "top": top, "title": title, "state": states[n][0], "text": states[n][1]} for n, top, title, _ in STEPS]}

    @app.get("/api/config")
    def get_config():
        preset, preset_problems = form_preset.load()
        return to_json({
            "preset": preset, "preset_problems": preset_problems, "preset_path": os.environ.get(form_preset.ENV),
            "defaults": {"output_dir": str(config.OUTPUTS), "raw_dir": os.environ.get("AGENTIC_DS_RAW_DIR") or (str(config.RAW) if config.RAW.is_dir() else ""),
                         "matches_file": str(config.MATCHES) if config.MATCHES.is_file() else "", "hc_log": str(config.OUTPUTS / "hc" / "hc_decisions.jsonl"),
                         "memory_path": str(config.OUTPUTS / "memory" / "memory.jsonl"), "limits": ag.DEFAULT_LIMITS, "sizes": ag.DEFAULT_SIZES},
            "stage_agents": ag.STAGE_AGENTS, "agent_names": labels.AGENT_NAMES, "agent_labels": labels.AGENT_LABELS, "phase_labels": labels.PHASE_LABELS, "stage_labels": labels.STAGE_LABELS,
            "mode_labels": labels.MODE_LABELS, "kind_labels": labels.KIND_LABELS, "summary_keys": labels.SUMMARY_KEYS,
            "decisions": list(DECISIONS), "decision_labels": DECISION_LABELS,
            "reason_required": list(REASON_REQUIRED), "passing": list(PASSING), "clusters": list(CLUSTERS),
            "career_phases": list(CAREER_PHASES), "size_of": ag.SIZE_OF, "memory_templates": memory_templates(),
            "circular_note": CIRCULAR_NOTE, "general_limits": GENERAL_LIMITS, "programs": program_catalog(),
            "code_labels": labels.CODE_LABELS})

    @app.post("/api/check")
    def check(values: dict = Body(...)):
        size = (values.get("sizes") or {}).get("retention") or ag.DEFAULT_SIZES["retention"]
        loops = {a: ag.loops(a, size, bool(values.get("matches_file"))) for a in ag.AGENTS}
        return {"problems": start_problems(manager, values), "loops": loops}

    @app.get("/api/runs")
    def list_runs(output_dir: str = Query(...)):
        return rn.saved_runs(output_dir)

    @app.post("/api/runs")
    def start(values: dict = Body(...)):
        problems = start_problems(manager, values)
        if problems:
            raise HTTPException(422, problems)
        thread = manager.start(values)
        return {"thread": thread, "output_dir": str(Path(values["output_dir"]))}

    @app.get("/api/runs/{thread}")
    def get_run(thread: str, output_dir: str = Query(...)):
        return run_state(output_dir, thread)

    @app.post("/api/runs/{thread}/answer")
    def answer(thread: str, output_dir: str = Query(...), body: dict = Body(...)):
        record = rn.find_run(output_dir, thread)
        if record is None:
            raise HTTPException(404, f"alur {thread} tidak ada di {output_dir}")
        if manager.running(thread) or thread in manager.asking:
            raise HTTPException(409, "Alur ini masih berjalan atau sedang menjawab pertanyaan; jawaban tidak dikirim.")
        values, gate, _ = manager.snapshot(output_dir, thread)
        if gate is None:
            raise HTTPException(409, "Tidak ada gerbang yang menunggu jawaban.")
        problem = answer_problem(gate, body, values)
        if problem:
            raise HTTPException(422, problem)
        if not manager.resume(output_dir, thread, record["agents"], body):
            raise HTTPException(409, "Alur ini masih berjalan; jawaban tidak dikirim dua kali.")
        return {"sent": True}

    @app.post("/api/runs/{thread}/retry")
    def retry(thread: str, output_dir: str = Query(...)):
        record = rn.find_run(output_dir, thread)
        if record is None:
            raise HTTPException(404, f"alur {thread} tidak ada di {output_dir}")
        if manager.running(thread) or thread in manager.asking:
            raise HTTPException(409, "Alur ini masih berjalan atau sedang menjawab pertanyaan.")
        _, gate, next_nodes = manager.snapshot(output_dir, thread)
        if gate is not None or not next_nodes:
            raise HTTPException(409, "Tidak ada node galat yang dapat diulang.")
        if not manager.retry(output_dir, thread, record["agents"]):
            raise HTTPException(409, "Alur ini masih berjalan.")
        return {"sent": True}

    @app.get("/api/runs/{thread}/questions")
    def questions(thread: str, output_dir: str = Query(...)):
        """Pertanyaan HC2 alur ini dan sisa batas agen Analytics per fase."""
        values, _, _ = manager.snapshot(output_dir, thread)
        if not values:
            raise HTTPException(404, f"alur {thread} tidak ada di {output_dir}")
        results = values.get("agent_results") or {}
        left = {a: qs.remaining_limits(values, a) for a in qs.ANALYSES if phase_result(results, a)}
        return to_json({"questions": qs.asked(values), "remaining": left, "asking": thread in manager.asking})

    @app.post("/api/runs/{thread}/ask")
    def ask(thread: str, output_dir: str = Query(...), body: dict = Body(...)):
        """Pertanyaan ke agen Analytics di gerbang HC2 (hanya membaca); dijalankan langsung, jawabannya dicatat."""
        record = rn.find_run(output_dir, thread)
        if record is None:
            raise HTTPException(404, f"alur {thread} tidak ada di {output_dir}")
        try:
            return to_json(manager.ask(output_dir, thread, record["agents"], str(body.get("analysis") or ""), str(body.get("question") or ""),
                                         str(body.get("kind") or "question")))
        except ValueError as e:
            raise HTTPException(409, str(e))

    @app.get("/api/runs/{thread}/preview")
    def preview(thread: str, output_dir: str = Query(...), key: str = Query(...)):
        import pandas as pd

        values, _, _ = manager.snapshot(output_dir, thread)
        path = (values.get("files") or {}).get(key)              # hanya berkas yang ditulis alur ini
        if not path or not Path(path).is_file() or Path(path).suffix != ".csv":
            raise HTTPException(404, f"berkas {key} tidak ada pada alur ini")
        return to_json(pd.read_csv(path, nrows=PREVIEW_ROWS))

    @app.get("/api/runs/{thread}/review")
    def review(thread: str, output_dir: str = Query(...)):
        values, _, _ = manager.snapshot(output_dir, thread)
        return to_json(review_data(values))

    @app.get("/api/runs/{thread}/hc1-review")
    def hc1_review_after(thread: str, output_dir: str = Query(...)):
        values, _, _ = manager.snapshot(output_dir, thread)
        return to_json(hc1_review(values))

    @app.get("/api/runs/{thread}/insight")
    def insight(thread: str, output_dir: str = Query(...)):
        values, _, _ = manager.snapshot(output_dir, thread)
        out = build_insight(values)
        if out.get("retention", {}).get("available"):
            out["retention"] = {k: v for k, v in out["retention"].items() if k != "employees"}   # tabel lengkap lewat unduhan CSV
        return to_json(out)

    @app.get("/api/runs/{thread}/insight.csv")
    def insight_csv(thread: str, output_dir: str = Query(...)):
        values, _, _ = manager.snapshot(output_dir, thread)
        out = build_insight(values)
        retention = out.get("retention") or {}
        if not retention.get("available"):
            raise HTTPException(404, out.get("reason") or retention.get("reason") or "insight belum tersedia")
        employees = retention["employees"].copy()
        for column in ("program_reason", "cell_recommendation"):
            if column in employees.columns:
                employees[column] = employees[column].map(labels.readable_text)
        return Response(employees.to_csv(index=False), media_type="text/csv; charset=utf-8",
                        headers={"Content-Disposition": "attachment; filename=insight_retention_employees.csv"})

    def ds_log(output_dir: str, thread: str) -> ds.DecisionSupportLog:
        if rn.find_run(output_dir, thread) is None:
            raise HTTPException(404, f"alur {thread} tidak ada di {output_dir}")
        return ds.DecisionSupportLog(rn.run_folder(output_dir, thread) / ds.LOG_FILE)

    @app.get("/api/runs/{thread}/decision-support")
    def decision_support(thread: str, output_dir: str = Query(...)):
        """Rekomendasi yang dinilai HR manager dan status tinjauannya; tersedia sesudah HC2 setuju."""
        log = ds_log(output_dir, thread)
        values, _, _ = manager.snapshot(output_dir, thread)
        insight = build_insight(values)
        rows = ds.review_table(values, log)
        return to_json({"available": bool(insight.get("available")), "reason": insight.get("reason"), "hc2": insight.get("hc2"),
                        "decisions": ds.DECISIONS, "note_required": list(ds.NOTE_REQUIRED), "kinds": ds.KINDS, "note_limit": ds.NOTE_LIMIT,
                        "rows": rows, "summary": ds.summary(rows), "log": str(log.path), "run_kind": values.get("hc_kind") or "runtime"})

    @app.post("/api/runs/{thread}/decision-support")
    def decision_support_record(thread: str, output_dir: str = Query(...), body: dict = Body(...)):
        log = ds_log(output_dir, thread)
        values, _, _ = manager.snapshot(output_dir, thread)
        out = log.record(values, str(body.get("key") or ""), str(body.get("decision") or ""), str(body.get("note") or ""), str(body.get("by") or ""))
        if not out["accepted"]:
            raise HTTPException(422, out["reason"])
        return out

    @app.get("/api/runs/{thread}/decision-support.csv")
    def decision_support_csv(thread: str, output_dir: str = Query(...)):
        log = ds_log(output_dir, thread)
        values, _, _ = manager.snapshot(output_dir, thread)
        frame = ds.export_frame(ds.review_table(values, log))
        frame["action"] = frame["action"].map(labels.readable_text)
        return Response(frame.to_csv(index=False), media_type="text/csv; charset=utf-8",
                        headers={"Content-Disposition": f"attachment; filename=decision_support_{thread}.csv"})

    @app.get("/api/runs/{thread}/feedback")
    def feedback(thread: str, output_dir: str = Query(...)):
        values, _, _ = manager.snapshot(output_dir, thread)
        return to_json(build_feedback(values))

    @app.post("/api/memory/entry")
    def memory_entry(body: dict = Body(...)):
        """Entri memori dari templat (isian manusia); sah atau tidaknya tetap diputuskan pemeriksa tahap saat gerbang menulisnya."""
        key, fields, description = body.get("key"), body.get("fields") or {}, str(body.get("description") or "")
        if key not in TEMPLATES:
            raise HTTPException(422, f"templat {key} tidak dikenal")
        needed = TEMPLATES[key][6]
        blank = [f for f in needed if str(fields.get(f, "")).strip() == ""]
        if not description.strip() or blank:
            raise HTTPException(422, "Deskripsi dan semua isian aturan wajib diisi.")
        try:
            return build_entry(key, fields, description, str(body.get("reason") or ""))
        except (TypeError, ValueError) as e:
            raise HTTPException(422, f"Isian aturan tidak sah: {e}")

    @app.get("/api/decisions")
    def decisions(path: str = Query(...)):
        return DecisionLog(path).all() if Path(path).is_file() else []

    @app.get("/api/locked")
    def locked_folders(output_dir: str = Query(...)):
        root = Path(output_dir)
        # alur dari antarmuka: <keluaran>/<thread>/locked/<thread>; alur dari CLI: <keluaran>/locked/<thread>
        folders = sorted({p for pattern in ("locked/*", "*/locked/*") for p in root.glob(pattern) if p.is_dir()}, key=lambda p: p.name, reverse=True)
        return [{"name": p.name, "path": str(p)} for p in folders]

    @app.get("/api/locked/verify")
    def locked_verify(folder: str = Query(...)):
        if not Path(folder).is_dir():
            raise HTTPException(404, f"folder {folder} tidak ada")
        v = lk.verify(Path(folder))
        return to_json({"files": {name: LOCK_STATUS[s] for name, s in v["files"].items()}, "manifest": v.get("manifest")})

    if static_dir and (Path(static_dir) / "index.html").is_file():
        root = Path(static_dir).resolve()
        if (root / "assets").is_dir():
            app.mount("/assets", StaticFiles(directory=root / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def page(path: str):
            if path.startswith("api/"):
                raise HTTPException(404)
            file = (root / path).resolve()
            inside = file.is_relative_to(root)                          # tidak melayani berkas di luar folder build
            return FileResponse(file if path and inside and file.is_file() else root / "index.html")
    return app
