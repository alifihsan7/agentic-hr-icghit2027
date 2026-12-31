"""Graf orkestrator LangGraph: tahap 1 sampai 6 dengan gerbang HC1, HC2, dan gerbang biaya.

from_raw: stage1 -> stage2 -> stage3 -> stage4 -> HC1 -> lock -> stage5 -> stage6 -> HC2. from_locked melewati agen tahap 3 dan lock.
HC1 `rework` kembali ke stage3; HC2 `rework` menjalankan `hc2_rework` lalu kembali ke HC2. Agen yang gagal menghentikan alur di
akhir tahapnya (`stopped_agent_failed_<tahap>`) agar tahap berbayar berikutnya tidak berjalan. Graf agen tahap 5 dipakai bila lulus
evaluasi; selain itu graf acuan, dan sumbernya tampil di HC2."""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import pandas as pd
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from agentic_ds import config
from agentic_ds.common import knowledge_graph as kg
from agentic_ds.common import kt_agent
from agentic_ds.common import neo4j_store
from agentic_ds.common.recommendation_checks import GENERAL_LIMITS
from agentic_ds.common.locked_files import write_csv
from agentic_ds.common.human_cooperate import DECISION_LABELS, DecisionLog
from agentic_ds.common.memory import Memory
from agentic_ds.orchestrator import agents as ag
from agentic_ds.orchestrator import lock as lk
from agentic_ds.orchestrator import questions as qs
from agentic_ds.orchestrator.gates import MEMORY_AGENTS, PASSING, WAITING_NOTE, ask, cost_check, gate_options, hc_check
from agentic_ds.orchestrator.state import MODES, PipelineState
from agentic_ds.stages.stage1_raw_data import loader
from agentic_ds.stages.stage2_preprocessing import pipeline as preprocessing
from agentic_ds.stages.stage3_enrichment import enrichment as enrichment_stage
from agentic_ds.stages.stage3_enrichment import external_context as context_stage
from agentic_ds.stages.stage4_validation import validation as validation_stage
from agentic_ds.stages.stage5_knowledge_transformation import graph as graph_stage
from agentic_ds.stages.stage6_analytics import analytics as analytics_stage
from agentic_ds.stages.stage6_analytics import development as an_dev
from agentic_ds.stages.stage6_analytics import retention as an_ret

MAIN_DATASET_LABEL = "dataset utama"
EXAMPLE_IDS = 5


def make_checkpointer(sqlite_path=None):
    """SQLite bila jalur diberikan (alur dapat dilanjutkan setelah proses berhenti); selain itu memori proses."""
    if not sqlite_path:
        return MemorySaver()
    from langgraph.checkpoint.sqlite import SqliteSaver

    Path(sqlite_path).parent.mkdir(parents=True, exist_ok=True)
    return SqliteSaver(sqlite3.connect(str(sqlite_path), check_same_thread=False))


def input_problems(state: dict) -> list[str]:
    """Masalah masukan yang membuat alur tidak dapat dimulai; dipakai CLI dan API web sebelum memanggil graf."""
    p = []
    mode, chosen = state.get("mode", "from_raw"), list(state.get("agents") or [])
    if mode not in MODES:
        p.append(f"mode must be one of {list(MODES)}")
    if not state.get("raw_dir") or not Path(state["raw_dir"]).is_dir():
        p.append("raw_dir must be an existing folder (stage 1 and 2 always read raw data)")
    if mode == "from_locked" and not (state.get("locked_dir") and Path(state["locked_dir"]).is_dir()):
        p.append("from_locked needs locked_dir: a folder with locked CSV files and their manifests")
    unknown = sorted(set(chosen) - set(ag.AGENTS))
    if unknown:
        p.append(f"unknown agents: {unknown}; choices: {list(ag.AGENTS)}")
    if state.get("matches_file") and not Path(state["matches_file"]).is_file():
        p.append("matches_file must be an existing file (the locked O*NET match table)")
    if mode == "from_locked" and set(chosen) & set(ag.STAGE_AGENTS["stage3_enrichment"]):
        p.append("from_locked skips stage 3, so Enrichment agents cannot run")
    storage = neo4j_store.connection_problem(neo4j_store.settings_from_env())     # Knowledge Graph disimpan di Neo4j (wajib)
    if storage:
        p.append(storage)
    request = state.get("hr_request")
    if request is not None:
        if "analytics" not in chosen:
            p.append("hr_request only applies together with analytics")
        if request.get("cluster") not in an_ret.CLUSTERS:
            p.append(f"hr_request cluster must be one of {list(an_ret.CLUSTERS)}")
        if request.get("phase") not in (None, *enrichment_stage.CAREER_PHASES):
            p.append(f"hr_request phase must be one of {enrichment_stage.CAREER_PHASES} or empty")
    return p


def thousands(n: int) -> str:
    """Angka dengan pemisah ribuan titik, mis. 1.470."""
    return f"{n:,}".replace(",", ".")


def build_graph(settings: ag.AgentSettings | None = None, checkpointer=None, without_checkpointer: bool = False):
    """`settings`: klien model untuk agen; None = agen yang diminta dilaporkan gagal (bukan diam-diam dilewati).
    `without_checkpointer=True` untuk LangGraph Studio, yang mengurus persistensi sendiri."""

    def out(state) -> Path:
        return Path(state.get("output_dir") or config.OUTPUTS)

    def round_dir(state, stage, n=None) -> Path:
        return out(state) / f"round{n or state.get('round', 1)}" / stage

    def chosen(state, agent) -> bool:
        return agent in (state.get("agents") or [])

    def page_fetch(state):
        return settings.fetch if settings is not None and settings.fetch else context_stage.cached_fetch(out(state) / "onet_page_cache")

    def locked_matches(state, preprocessed):
        return context_stage.load_matches(state["matches_file"], list(context_stage.job_levels(preprocessed)))

    def memory(state):
        return Memory(state["memory_path"]) if state.get("memory_path") else None

    def rework_note(state, point):
        """Catatan keputusan terakhir di gerbang `point` (None bila belum ada). Tahap 3 hanya berjalan lagi sesudah HC1 `rework`."""
        return ((state.get("decisions") or {}).get(point) or {}).get("reason")

    def hc_log(state):
        return DecisionLog(state.get("hc_log") or config.OUTPUTS / "hc" / "hc_decisions.jsonl")

    def run(state, agent, folder, function):
        if settings is None:
            return {"agent": agent, "status": ag.FAILED, "error": "no AgentSettings given to build_graph"}
        return ag.run_safely(agent, Path(folder), function)

    def agent_line(r: dict) -> str:
        if r["status"] == ag.FAILED:
            return f"agen {_name(r)}: gagal ({r.get('error')})"
        return f"agen {_name(r)}: {r['status']}, {r.get('steps')} langkah, {r.get('tokens')} token"

    def failure_stop(stage, results) -> dict:
        """Pembaruan status berhenti bila ada agen tahap ini yang gagal; {} bila tidak ada."""
        failed = [a for a in ag.STAGE_AGENTS[stage] if a in results and ag.agent_failed(results[a])]
        if not failed:
            return {}
        return {"status": f"stopped_agent_failed_{stage}",
                "log": [f"{stage}: alur berhenti karena agen gagal ({', '.join(failed)}); mulai alur baru setelah penyebabnya diatasi"]}

    # Gerbang biaya
    def cost_gate(state, stage):
        """Mengembalikan (state dengan batas yang disetujui, pembaruan state); pembaruan berstatus stopped bila ditolak."""
        selected = [a for a in ag.STAGE_AGENTS[stage] if chosen(state, a)]
        if not selected:
            return state, {}
        size_keys = sorted({ag.SIZE_OF[a] for a in selected if a in ag.SIZE_OF})
        plan = [{"agent": a, "limits": ag.limits_for(state, a), **({"size": ag.size_for(state, ag.SIZE_OF[a])} if a in ag.SIZE_OF else {})}
                for a in selected]
        for i in plan:
            i["loops"] = ag.loops(i["agent"], i.get("size", 0), bool(state.get("matches_file")))
        used = sum(int(r.get("tokens") or 0) for r in (state.get("agent_results") or {}).values())
        if state.get("cost_gates"):
            answer = ask({"point": "cost", "stage": stage, "plan": plan, "tokens_used_so_far": used,
                          "question": "Setujui batas panggilan dan token untuk tahap ini, ubah batasnya, atau hentikan alur."},
                         cost_check(selected, size_keys))
        else:
            answer = {"approve": True, "reason": "approved before the run"}
        limits = dict(state.get("limits") or {})
        for a, changed in (answer.get("limits") or {}).items():
            limits[a] = {**ag.limits_for(state, a), **changed}
        sizes = {**(state.get("sizes") or {}), **(answer.get("sizes") or {})}
        record = {"date": time.strftime("%Y-%m-%dT%H:%M:%S"), "stage": stage, "approve": answer["approve"], "reason": answer.get("reason", ""),
                  "gate": bool(state.get("cost_gates")), "limits": {a: ag.limits_for({"limits": limits}, a) for a in selected},
                  "sizes": {k: ag.size_for({"sizes": sizes}, k) for k in size_keys}}
        f = out(state) / "cost_approvals.jsonl"
        f.parent.mkdir(parents=True, exist_ok=True)
        with open(f, "a", encoding="utf-8") as h:
            h.write(json.dumps(record, ensure_ascii=False) + "\n")
        update = {"cost_approvals": [record], "limits": limits, "sizes": sizes}
        if not answer["approve"]:
            return state, {**update, "status": f"stopped_cost_{stage}", "log": [f"{stage}: biaya tidak disetujui ({answer.get('reason')}); alur berhenti"]}
        return {**state, "limits": limits, "sizes": sizes}, update

    # Tahap 1 dan 2
    def stage1(state):
        problems = input_problems(state)
        if problems:
            return {"status": "stopped_invalid_input", "log": ["masukan tidak sah: " + "; ".join(problems)]}
        rows = len(loader.load(state["raw_dir"]))
        return {"round": 0, "log": [f"stage1_raw_data: data IBM HR Attrition ditemukan, {thousands(rows)} baris"]}

    def stage2(state):
        try:
            r = preprocessing.run(state["raw_dir"], out(state) / "stage2_preprocessing")
        except preprocessing.RawDataError as e:
            return {"status": "stopped_raw_data_invalid", "log": [f"stage2_preprocessing: raw data tidak bisa dipakai, {e}; alur dihentikan"]}
        files = {**(state.get("files") or {}), "preprocessed": r["file"]}
        rows, columns = r["shape"]
        constant = r["constant_columns"]
        return {"files": files, "log": [f"stage2_preprocessing: {thousands(rows)} baris, {columns} kolom"
                                        + (f"; {len(constant)} kolom bernilai tetap dibuang ({', '.join(constant)})" if constant else "")]}

    # Tahap 3
    def stage3_locked(state):
        folder, files = Path(state["locked_dir"]), dict(state.get("files") or {})
        v = lk.verify(folder)
        if v["status"] == lk.HASH_MISMATCH:
            return {"status": "stopped_locked_mismatch", "log": [f"stage3: data terkunci tidak cocok dengan manifest: {v['files']}"]}
        if v["status"] != lk.MATCH:
            return {"status": "stopped_locked_missing", "log": [f"stage3: data terkunci {v['status']}; tidak ada data terkunci yang cocok"]}
        files.update(data=str(folder / lk.DATA_FILE), feature_spec=str(folder / lk.SPEC_FILE))
        if (folder / lk.CONTEXT_FILE).is_file():
            files["context"] = str(folder / lk.CONTEXT_FILE)
        spec = json.loads(Path(files["feature_spec"]).read_text(encoding="utf-8"))
        return {"round": 1, "files": files, "approved": {"features": [f["name"] for f in spec]}, "proposals": {}, "log": ["stage3: data terkunci match"]}

    def stage3(state):
        if state.get("mode") == "from_locked":
            return stage3_locked(state)
        state, update = cost_gate(state, "stage3_enrichment")
        if update.get("status"):
            return update
        n = state.get("round", 0) + 1
        folder = round_dir(state, "stage3_enrichment", n)
        files, results, log, proposals = dict(state.get("files") or {}), dict(state.get("agent_results") or {}), [], {}
        note = rework_note(state, "HC1")
        previous = (state.get("proposals") or {}).get("features") or []
        feature_note = (f"Correction from the human data scientist at HC1 after round {n - 1}: {note}\nYour proposals in round {n - 1}: "
                        f"{previous or 'none'}. Follow the correction; the human decides again at HC1.") if note else None
        context_note = (f"Correction from the human data scientist at HC1 after round {n - 1}: {note}\nRecord the context for every pair "
                        "again, following the correction where it concerns a pair; the human decides again at HC1.") if note else None
        df = enrichment_stage.enrich(pd.read_csv(files["preprocessed"]))
        if chosen(state, "enrichment"):
            held = {}

            def features():
                summary, held["spec"] = ag.retention_enrichment(settings, df, ag.limits_for(state, "enrichment"), folder / "agent", f"round{n}",
                                                                correction=feature_note)
                return summary
            r = results["enrichment"] = run(state, "enrichment", folder / "agent", features)
            spec = held.get("spec") or []
            f = folder / "feature_proposals.json"
            f.write_text(json.dumps(spec, ensure_ascii=False, indent=1), encoding="utf-8")
            files["feature_proposals"] = str(f)
            proposals["features"] = [p["name"] for p in spec]
            log.append(agent_line(r) + (f", {len(spec)} usulan fitur" if r["status"] != ag.FAILED else ""))
        if chosen(state, "enrichment") and state.get("matches_file"):
            pre = pd.read_csv(files["preprocessed"])
            try:
                matches = locked_matches(state, pre)
            except (ValueError, KeyError, OSError) as e:
                return {**update, "status": "stopped_invalid_matches", "log": [f"stage3: tabel padanan O*NET tidak sah: {e}"[:400]]}
            held = {}

            def external():
                summary, held["table"] = ag.context_enrichment(settings, matches, context_stage.job_levels(pre), ag.limits_for(state, "enrichment"),
                                                               folder / "agent" / "context", f"round{n}", out(state) / "onet_page_cache",
                                                               correction=context_note)
                return summary
            r = run(state, "enrichment", folder / "agent" / "context", external)
            results["enrichment"] = ag.merge_context(results.get("enrichment"), r)
            if held.get("table") is not None:
                f = folder / lk.CONTEXT_FILE
                f.write_text(json.dumps(held["table"], ensure_ascii=False, indent=1), encoding="utf-8")
                files["context"] = str(f)
            log.append(agent_line({**r, "agent": "enrichment (konteks)"}) + (f", {r.get('records')} pasangan tercatat, {r.get('unavailable')} tidak tersedia"
                                                                            if r["status"] != ag.FAILED else ""))
        elif chosen(state, "enrichment"):
            log.append("stage3: konteks eksternal dilewati (tabel padanan O*NET belum dikunci; isi matches_file)")
        files["data"] = str(write_csv(df, folder / lk.DATA_FILE))
        stop = failure_stop("stage3_enrichment", results)
        return {**update, "round": n, "files": files, "agent_results": results, "proposals": proposals,
                "log": [f"stage3_enrichment putaran {n}: {len(df)} karyawan"] + [f"stage3: catatan koreksi HC1 diteruskan ke agen: {note}"] * bool(note)
                + log + stop.get("log", []), "status": stop.get("status", "")}

    # Tahap 4
    def stage4(state):
        state, update = cost_gate(state, "stage4_validation")
        if update.get("status"):
            return update
        folder, files = round_dir(state, "stage4_validation"), state["files"]
        folder.mkdir(parents=True, exist_ok=True)
        results, log, mem = dict(state.get("agent_results") or {}), [], memory(state)
        df, ref = pd.read_csv(files["data"]), pd.read_csv(files["preprocessed"])
        spec_file = files.get("feature_spec") if state.get("mode") == "from_locked" else files.get("feature_proposals")
        spec = json.loads(Path(spec_file).read_text(encoding="utf-8")) if spec_file else []
        checks = validation_stage.run_checks(df, reference=ref, feature_spec=spec or None)
        (folder / "checks.json").write_text(json.dumps(ag.simple(checks), ensure_ascii=False, indent=1), encoding="utf-8")
        validation = {"rows": checks["rows"], "affected_rows": checks["affected_rows"], "issues": {k: len(v) for k, v in checks["issues"].items()},
                      "examples": {k: v[:EXAMPLE_IDS] for k, v in checks["issues"].items()}, "skipped": checks["skipped"],
                      "features": ag.simple(checks["features"]), "report": str(folder / "checks.json")}
        log.append(f"stage4: {checks['affected_rows']} dari {checks['rows']} baris dengan isu")
        if files.get("context"):
            if state.get("matches_file"):
                table = json.loads(Path(files["context"]).read_text(encoding="utf-8"))
                c = validation_stage.check_context(table, locked_matches(state, ref), page_fetch(state))
                validation["context"] = ag.simple(c)
                log.append(f"stage4 konteks: {c['records']} pasangan tercatat, {len(c['unavailable'])} tidak tersedia, {len(c['issues'])} dengan isu")
            else:
                log.append("stage4 konteks: tidak diperiksa ulang (tanpa matches_file)")
        if chosen(state, "validation"):
            r = results["validation"] = run(state, "validation", folder / "agent", lambda: ag.validation(
                settings, df, ref, spec, mem, ag.limits_for(state, "validation"), folder / "agent", f"round{state['round']}"))
            log.append(agent_line(r) + (f", {r.get('findings')} temuan" if r["status"] != ag.FAILED else ""))
        stop = failure_stop("stage4_validation", results)
        return {**update, **stop, "validation": validation, "agent_results": results, "log": log + stop.get("log", [])}

    # Memori dari gerbang
    def memory_checks(state, agent, analysis, mem):
        files = state["files"]
        if agent == "validation":
            return validation_stage.memory_check(pd.read_csv(files["preprocessed"]))
        if agent == "kt":
            return kt_agent.memory_check(graph_stage.setup(graph_stage.read_graph_table(files["data"], files.get("context"))), mem)
        if agent == "analytics":
            return an_dev.memory_check(mem) if analysis == an_dev.ANALYSIS else an_ret.evidence_check(mem)
        return None

    def apply_memory(state, answer, hc_id, point):
        mem, written, revoked, log = memory(state), [], [], []
        for e in answer.get("memory") or []:
            if mem is None:
                r = {"accepted": False, "reason": "memory is off (no memory_path)"}
            else:
                try:
                    r = mem.write(agent=e["agent"], dataset=e["dataset"], category=e["category"], rule=e["rule"], description=str(e["description"]),
                                  decision=e["decision"], reason=str(e.get("reason") or f"see {hc_id}"), author="human",
                                  check=memory_checks(state, e["agent"], e["dataset"], mem), hc_source=hc_id)
                except Exception as ex:                                      # noqa: BLE001  galat ditampilkan, alur lanjut
                    r = {"accepted": False, "reason": f"{type(ex).__name__}: {ex}"[:200]}
            written.append({**{k: r.get(k) for k in ("accepted", "id", "reason") if k in r}, "agent": e["agent"], "dataset": e["dataset"],
                            "category": e["category"], "hc_source": hc_id})
        allowed = MEMORY_AGENTS[point]
        for e in answer.get("memory_revoke") or []:
            active = {x["id"]: x for x in mem.active()} if mem is not None else {}
            if e["id"] not in active or active[e["id"]]["agent"] not in allowed:
                r = {"revoked": False, "reason": f"no active entry {e['id']} for {'/'.join(allowed)}"}
            else:
                r = mem.revoke(e["id"], f"{e['reason']} ({hc_id})", author="human")
            revoked.append({**r, "id": e["id"], "hc_source": hc_id})
        if written:
            log.append(f"memori dari {hc_id}: {sum(bool(w['accepted']) for w in written)} dari {len(written)} entri ditulis")
        if revoked:
            log.append(f"memori dari {hc_id}: {sum(bool(r['revoked']) for r in revoked)} dari {len(revoked)} entri dicabut")
        return {"memory_written": written, "memory_revoked": revoked, "log": log}

    def memory_entries(state, point):
        mem = memory(state)
        if mem is None:
            return []
        return [{k: e.get(k) for k in ("id", "agent", "dataset", "category", "rule", "description", "hc_source")}
                for e in mem.active() if e["agent"] in MEMORY_AGENTS[point]]

    # HC1
    def record(state, point, subject, finding, answer, impact=""):
        r = hc_log(state).record(point=point, dataset=MAIN_DATASET_LABEL,
                                 subject=subject, finding=finding, decision=answer["decision"], reason=str(answer.get("reason") or "").strip(),
                                 kind=state.get("hc_kind") or "runtime", impact=impact, author="human", source="orchestrator")
        if not r["accepted"]:
            raise RuntimeError(f"{point} decision was not recorded: {r['reason']}")
        return r["id"]

    def hc1(state):
        finding = gate_text(state, "HC1")
        proposals = state.get("proposals") or {}
        feature_names = proposals.get("features") or []
        review = hc1_review(state)
        context = review["context"]
        pairs = [context_stage.pair_key(r["department"], r["job_role"]) for r in (context or {}).get("records") or []]
        closed = "locked" if state.get("mode") == "from_locked" else "rounds" if state.get("round", 1) >= state.get("max_rounds", 2) else None
        answer = ask({"point": "HC1", "question": "Tinjau hasil Validation, lalu putuskan. Bila setuju dengan koreksi: pilih fitur domain"
                      + (" dan tandai pasangan konteks eksternal yang ditolak." if context else "."),
                      "options": gate_options("HC1", closed), "waiting_note": WAITING_NOTE,
                      "summary": finding, "round": state.get("round"), "memory_entries": memory_entries(state, "HC1"), **review},
                     hc_check("HC1", feature_names, context_pairs=pairs, rework_allowed=closed is None))
        rejected = list(answer.get("context_rejected") or [])
        decision = answer["decision"]
        impact = (f"putaran enrichment ke-{state.get('round')}" + (f"; konteks ditolak: {', '.join(rejected)}" if rejected else "")
                  + ("; agen Enrichment diminta memperbaiki" if decision == "rework" else ""))
        hc_id = record(state, "HC1", "Laporan Validation dan data hasil Enrichment", finding, answer, impact=impact)
        update = {"hc_ids": [hc_id], "decisions": {**(state.get("decisions") or {}), "HC1": {"id": hc_id, "decision": decision, "reason": answer.get("reason", "")}},
                  "log": [f"HC1: {DECISION_LABELS[decision]} ({hc_id})"], "status": ""}
        if decision in PASSING and state.get("mode") != "from_locked":
            features = feature_names if decision == "approve" else list(answer.get("features") or [])
            update["approved"] = {"features": list(features), "context_rejected": rejected}
        m = apply_memory(state, answer, hc_id, "HC1")
        return {**update, "memory_written": m["memory_written"], "memory_revoked": m["memory_revoked"], "log": update["log"] + m["log"]}

    def lock(state, config):
        files, approved, hc = dict(state["files"]), state.get("approved") or {}, state["decisions"]["HC1"]
        thread = (config or {}).get("configurable", {}).get("thread_id", "no_thread")
        folder, log = out(state) / "locked" / str(thread), []
        try:
            spec = json.loads(Path(files["feature_proposals"]).read_text(encoding="utf-8")) if files.get("feature_proposals") else []
            approved_spec = enrichment_stage.approved_spec(spec, {name: f"{hc['id']} {hc['decision']}" for name in approved.get("features", [])})
            v = state.get("validation") or {}
            context = None
            if files.get("context"):
                table, rejected = json.loads(Path(files["context"]).read_text(encoding="utf-8")), set(approved.get("context_rejected") or [])
                keep = lambda r: context_stage.pair_key(r["department"], r["job_role"]) not in rejected
                context = {**table, "records": [r for r in table["records"] if keep(r)], "rejected_at_hc1": sorted(rejected), "hc_id": hc["id"]}
            r = lk.lock(folder, pd.read_csv(files["data"]), hc=hc, thread=thread, round_=state["round"],
                        derived_from={"preprocessed": files["preprocessed"], **({"matches": state["matches_file"]} if state.get("matches_file") else {})},
                        feature_spec=approved_spec, context=context,
                        checks={"validation_affected_rows": v.get("affected_rows"), "validation_issues": v.get("issues"),
                                **({"context_issues": (v.get("context") or {}).get("issues")} if context is not None else {})})
            files.update(data=r["files"][lk.DATA_FILE], feature_spec=r["files"][lk.SPEC_FILE])
            if context is not None:
                files["proposed_context"] = files["context"]
                files["context"] = r["files"][lk.CONTEXT_FILE]
                log.append(f"lock: konteks eksternal dikunci, {len(context['records'])} pasangan ({len(context['rejected_at_hc1'])} ditolak di HC1)")
            log.append(f"lock: data dikunci, {len(approved_spec)} fitur domain disetujui ({r['manifest']})")
        except Exception as e:                                               # noqa: BLE001  galat dibuat terlihat, alur berhenti
            return {"status": "stopped_lock_failed", "log": [f"penguncian gagal: {type(e).__name__}: {e}"[:400]]}
        return {"files": {**files, "locked_dir": str(folder)}, "log": log}

    # Tahap 5
    def stage5(state, config):
        state, update = cost_gate(state, "stage5_knowledge_transformation")
        if update.get("status"):
            return update
        folder, files = round_dir(state, "stage5_knowledge_transformation"), state["files"]
        folder.mkdir(parents=True, exist_ok=True)
        results, log, mem = dict(state.get("agent_results") or {}), [], memory(state)
        df = graph_stage.read_graph_table(files["data"], files.get("context"))   # data terkunci + pasangan jabatan + konteks
        namespace = run_namespace(config)                                     # satu graf per alur di Neo4j
        nodes, rels = kg.assemble(df, graph_stage.REFERENCE_CONFIG, namespace)
        reference_passed = kg.evaluate(nodes, rels, df, graph_stage.REFERENCE_CONFIG)["passed"]
        cfg, source = graph_stage.REFERENCE_CONFIG, "reference"
        agent = "knowledge_transformation"
        if chosen(state, agent):
            held = {}

            def transform():
                summary, held["cfg"] = ag.knowledge_transformation(settings, graph_stage, df, mem, ag.limits_for(state, agent), folder / "agent",
                                                                   f"round{state['round']}")
                return summary
            r = results[agent] = run(state, agent, folder / "agent", transform)
            log.append(agent_line(r) + (f", graf lulus: {r.get('passed')}" if r["status"] != ag.FAILED else ""))
            if held.get("cfg") is not None:
                cfg, source = held["cfg"], "agent"
                nodes, rels = kg.assemble(df, cfg, namespace)
        f = folder / "graph_config.json"
        f.write_text(json.dumps({"source": source, "namespace": namespace, "config": cfg}, ensure_ascii=False, indent=1), encoding="utf-8")
        graph = {"source": source, "config_file": str(f), "namespace": namespace, "nodes": len(nodes), "relations": len(rels), "reference_passed": reference_passed}
        log.append(f"stage5: graf {'agen' if source == 'agent' else 'acuan (konfigurasi tetap di kode)'}, {len(nodes)} node, {len(rels)} relasi")
        try:                                                                 # graf yang dipakai Analytics disimpan di Neo4j (wajib)
            graph["neo4j"] = neo4j_store.replace_graph(neo4j_store.settings_from_env(), nodes, rels, namespace)
        except Exception as e:                                               # noqa: BLE001  alur berhenti: tahap 6 membaca graf dari Neo4j
            return {**update, "graph": graph, "agent_results": results, "status": "stopped_neo4j_failed_stage5",
                    "log": log + [f"stage5: graf tidak tersimpan di Neo4j ({type(e).__name__}: {e})"[:400]]}
        log.append(f"stage5: graf disimpan di Neo4j, ruang nama {namespace}: {graph['neo4j']['neo4j_nodes']} node, {graph['neo4j']['neo4j_relations']} relasi")
        stop = failure_stop("stage5_knowledge_transformation", results)
        return {**update, **stop, "graph": graph, "agent_results": results, "log": log + stop.get("log", [])}

    # Tahap 6
    def stage6(state):
        state, update = cost_gate(state, "stage6_analytics")
        if update.get("status"):
            return update
        folder, files = round_dir(state, "stage6_analytics"), state["files"]
        results, log, mem = dict(state.get("agent_results") or {}), [], memory(state)
        try:
            df, nodes, rels = stored_graph(state)                             # graf dari Neo4j, dicocokkan dengan rakitan
        except Exception as e:                                               # noqa: BLE001  tanpa graf tersimpan tidak ada analisis
            return {**update, "status": "stopped_neo4j_failed_stage6", "log": [f"stage6: graf tidak dapat dibaca dari Neo4j ({type(e).__name__}: {e})"[:400]]}
        log.append(f"stage6: graf dibaca dari Neo4j, ruang nama {state['graph']['namespace']}: {len(nodes)} node, {len(rels)} relasi, cocok dengan rakitan")
        spec = json.loads(Path(files["feature_spec"]).read_text(encoding="utf-8")) if files.get("feature_spec") else []
        if not chosen(state, "analytics"):
            log.append("stage6: dilewati (agen analytics tidak dipilih)")
        else:
            limits, phases = ag.limits_for(state, "analytics"), {}
            runners = {"retention": lambda out_dir, name: ag.retention_analytics(
                settings, an_ret.prepare_data(nodes, rels, df.set_index(an_ret.ID)[an_ret.LABEL], list(df.columns), spec),
                state.get("hr_request"), mem, limits, out_dir, name, ag.size_for(state, "retention")),
                       "development": lambda out_dir, name: ag.development_analytics(settings, an_dev.prepare_data(nodes, rels, memory=mem), limits,
                                                                                   out_dir, name, mem)}
            for analysis in analytics_stage.PHASES:                          # batas berlaku per fase, seperti fase Enrichment
                out_dir, name = folder / "analytics" / analysis, f"round{state['round']}_{analysis}"
                r = phases[analysis] = {**run(state, "analytics", out_dir, lambda: runners[analysis](out_dir, name)), "phase": analysis}
                log.append(agent_line(r) + (f", {len(r.get('recommendations') or [])} rekomendasi" if r["status"] != ag.FAILED else "")
                           + (f", program retensi {r['recommended']} dari {r['requested']} karyawan B+C" if r.get("requested") is not None else "")
                           + (f", rekomendasi individu {r['individual_recommendations']} dari {r['individual_requested']} karyawan prioritas tinggi"
                              if r.get("individual_requested") is not None else ""))
            results["analytics"] = analytics_stage.combine_phases(phases)
        stop = failure_stop("stage6_analytics", results)
        return {**update, **stop, "agent_results": results, "log": log + stop.get("log", [])}

    # HC2
    def hc2(state):
        finding = gate_text(state, "HC2")
        ran = [p for p in qs.ANALYSES if qs.phase_ran(state, p)]
        phases = [p for p in ran if qs.budget_left(state, p)]            # fase yang masih dapat direvisi agen
        closed = None if phases else "budget" if ran else "not_run"
        answer = ask({"point": "HC2", "question": "Tinjau arah analisis dan rekomendasi, lalu putuskan.", "summary": finding,
                      "options": gate_options("HC2", closed), "waiting_note": WAITING_NOTE, "phases": phases,
                      "memory_entries": memory_entries(state, "HC2")},
                     hc_check("HC2", revision_check=lambda ids: qs.revision_problem(state, ids), rework_allowed=bool(phases), phases=phases))
        decision = answer["decision"]
        chosen_revisions = list(answer.get("revisions") or [])
        rework_phases = list(answer.get("phases") or phases) if decision == "rework" else []
        impact = (f"rekomendasi revisi dipakai: {', '.join(chosen_revisions)}" if chosen_revisions else
                  f"agen Analytics diminta merevisi fase {', '.join(rework_phases)}" if rework_phases else "")
        hc_id = record(state, "HC2", "Arah analisis dan rekomendasi (tahap 6)", finding, answer, impact=impact)
        m = apply_memory(state, answer, hc_id, "HC2")
        update = {"hc_ids": [hc_id], "decisions": {**(state.get("decisions") or {}), "HC2": {"id": hc_id, "decision": decision, "reason": answer.get("reason", ""),
                                                                                             **({"revisions": chosen_revisions} if chosen_revisions else {}),
                                                                                             **({"phases": rework_phases} if rework_phases else {})}},
                  "status": "" if decision == "rework" else "finished",
                  "memory_written": m["memory_written"], "memory_revoked": m["memory_revoked"],
                  "log": [f"HC2: {DECISION_LABELS[decision]} ({hc_id})"] + m["log"] + [f"HC2: {impact}"] * bool(impact)}
        if chosen_revisions:
            update["agent_results"] = qs.apply_revisions(state, chosen_revisions)
        return update

    def hc2_rework(state):
        """Revisi agen Analytics atas catatan koreksi HC2 untuk fase yang dipilih; revisinya langsung dipakai, lalu kembali ke HC2.
        Biaya memakai sisa batas agen Analytics, jadi sisa batas itulah yang membatasi jumlah koreksi."""
        hc = state["decisions"]["HC2"]
        log, revised = [], []
        for phase in hc.get("phases") or []:
            error = qs.problem(state, phase, hc["reason"], "revision") or (None if settings is not None else "no AgentSettings given to build_graph")
            if error:
                log.append(f"hc2_rework {phase}: tidak dijalankan ({error})")
                continue
            try:
                r = qs.ask(state, phase, hc["reason"], settings, kind="revision")
            except Exception as e:          # galat agen dicatat; manusia memutuskan lagi di HC2
                log.append(f"hc2_rework {phase}: agen gagal ({type(e).__name__}: {e})"[:400])
                continue
            log.append(f"hc2_rework {phase}: {r['id']} {r['status']}, {len(r.get('recommendations') or [])} rekomendasi direvisi, {r['tokens']} token")
            if r["status"] == "revised":
                revised.append(r["id"])
        update = {"log": log}
        if revised:
            update["agent_results"] = qs.apply_revisions(state, revised)
        return update

    def stopped(state) -> bool:
        return str(state.get("status", "")).startswith("stopped")

    def after(next_node):
        return lambda state: END if stopped(state) else next_node

    def after_hc1(state):
        if stopped(state):
            return END
        if state["decisions"]["HC1"]["decision"] == "rework":
            return "stage3_enrichment"
        return "stage5_knowledge_transformation" if state.get("mode") == "from_locked" else "lock"

    b = StateGraph(PipelineState)
    for name, fn in [("stage1_raw_data", stage1), ("stage2_preprocessing", stage2), ("stage3_enrichment", stage3), ("stage4_validation", stage4),
                     ("hc1", hc1), ("lock", lock), ("stage5_knowledge_transformation", stage5), ("stage6_analytics", stage6), ("hc2", hc2),
                     ("hc2_rework", hc2_rework)]:
        b.add_node(name, fn)
    b.add_edge(START, "stage1_raw_data")
    for a, nxt in [("stage1_raw_data", "stage2_preprocessing"), ("stage2_preprocessing", "stage3_enrichment"), ("stage3_enrichment", "stage4_validation"),
                   ("stage4_validation", "hc1"), ("lock", "stage5_knowledge_transformation"), ("stage5_knowledge_transformation", "stage6_analytics"),
                   ("stage6_analytics", "hc2")]:
        b.add_conditional_edges(a, after(nxt), [nxt, END])
    b.add_conditional_edges("hc1", after_hc1, ["stage3_enrichment", "lock", "stage5_knowledge_transformation", END])
    b.add_conditional_edges("hc2", lambda state: "hc2_rework" if state["decisions"]["HC2"]["decision"] == "rework" else END, ["hc2_rework", END])
    b.add_edge("hc2_rework", "hc2")
    return b.compile(checkpointer=None if without_checkpointer else (checkpointer or MemorySaver()))


def hc1_review(state: dict) -> dict:
    """Isi tinjauan HC1: dipakai gerbang dan tetap dibaca sesudah gerbang dijawab."""
    files = state.get("files") or {}
    validation = state.get("validation") or {}
    read = lambda key: json.loads(Path(files[key]).read_text(encoding="utf-8")) if files.get(key) else None
    return {"feature_proposals": read("feature_proposals") or [], "feature_checks": validation.get("features"),
            "context": read("proposed_context") or read("context"), "context_checks": validation.get("context")}


def run_namespace(config) -> str:
    """Ruang nama graf satu alur di Neo4j: `run_<thread>`."""
    return f"run_{config['configurable']['thread_id']}"


def stored_graph(state: dict):
    """(tabel graf, nodes, rels) dengan graf dibaca dari Neo4j dan dicocokkan dengan graf yang dirakit dari data terkunci dan konfigurasi
    alur; GraphMismatch bila berbeda. Dipakai tahap 6 dan sesi tanya/revisi HC2."""
    df = graph_stage.read_graph_table(state["files"]["data"], state["files"].get("context"))
    saved = json.loads(Path(state["graph"]["config_file"]).read_text(encoding="utf-8"))
    nodes, rels = neo4j_store.verified_graph(neo4j_store.settings_from_env(), saved["namespace"], *kg.assemble(df, saved["config"], saved["namespace"]))
    return df, nodes, rels


# Ringkasan gerbang
STAGE_OF_POINT = {"HC1": ("stage3_enrichment", "stage4_validation"), "HC2": ("stage5_knowledge_transformation", "stage6_analytics")}


def _name(r: dict) -> str:
    return r["agent"] + (f" fase {r['phase']}" if r.get("phase") else "")


def _agent_text(r: dict) -> str:
    if r["status"] == ag.FAILED:
        return f"Agen {_name(r)}: gagal ({r.get('error')})."
    keys = [k for k in ("feature_status", "program_status", "program_counts", "context_status", "context_records", "context_unavailable", "recommended", "requested", "proposals", "rejected_proposals", "findings", "flagged_employees", "passed",
                        "guardrail_rejections", "checker_rejections", "rejected_recommendations", "memory_applied") if r.get(k) is not None]
    text = f"Agen {_name(r)}: {r['status']}, {r.get('steps')} langkah, {r.get('tokens')} token; " + ", ".join(f"{k} {r[k]}" for k in keys) + "."
    if r.get("findings_by_category"):
        text += f" Temuan per kategori: {r['findings_by_category']}."
    if r.get("summary"):
        text += f" Ringkasan agen (dilaporkan agen, belum diverifikasi manusia): {r['summary']}"
    return text


def _recommendation_text(r: dict) -> str:
    """Rekomendasi yang diterima kode, utuh (bukan laporan agen), agar HC2 memutuskan atas isinya."""
    parts = []
    for c in r.get("recommendations") or []:
        items = "".join(f"\n    {i}. {x.get('action', '')} [bukti: {', '.join(x.get('evidence_columns') or [])}]"
                           + (f" [bukti ini juga fitur model pembentuk cluster: {', '.join(x['evidence_model_features'])}]" if x.get("evidence_model_features") else "")
                           + f" {x.get('reason', '')}" for i, x in enumerate(c.get("recommendations") or [], 1) if isinstance(x, dict))
        where = f"{c['phase']} | Cluster {c['cluster']} | n={c.get('n')}, keluar {c.get('exited')}" if "phase" in c else f"{c['level']} {c['subject']}"
        program = (f"\n    Program: {c['program']}" + (f" + pendamping {c['supporting_program']}" if c.get("supporting_program") else "")
                   + f" [dasar: {', '.join(c.get('program_basis') or [])}]") if c.get("program") else ""
        parts.append(f"\n- [{where}] {c.get('summary', '')}{items}{program}\n    Batas: {c.get('limits', '')}")
    return "".join(parts)


def _program_text(path) -> str:
    """Program retensi per karyawan dari berkas fase Retention: id, program, pendamping, dan alasan agen."""
    if not Path(path).is_file():
        return "berkas program tidak ada."
    rows = pd.read_csv(path).to_dict("records")
    return "".join(f"\n- {r['EmployeeNumber']}: {r['recommended_retention_program']}"
                       + (f" + {r['supporting_program']}" if isinstance(r["supporting_program"], str) else "") + f" ({r['program_reason']})"
                       for r in rows) or "tidak ada."


def gate_text(state: dict, point: str) -> str:
    """Ringkasan untuk manusia di gerbang: hasil kode lebih dulu, laporan agen ditandai sebagai laporan agen."""
    lines = []
    if point == "HC1":
        r = state.get("validation")
        if r:
            lines.append(f"Validation (pemeriksa kode): {r['affected_rows']} dari {r['rows']} baris dengan isu {r['issues']}; contoh id {r['examples']}. Laporan {r['report']}.")
            if r.get("context"):
                c = r["context"]
                lines.append(f"Konteks eksternal O*NET (pemeriksa kode): {c['records']} dari {c['pairs']} pasangan tercatat, tidak tersedia {c['unavailable']}, "
                             f"isu {c['issues'] or 'tidak ada'}. Isi tetap dinilai manusia.")
        else:
            lines.append("Validation: tidak ada data.")
    else:
        g = state.get("graph")
        if g:
            lines.append(f"Graf: sumber {'agen KT (lulus evaluasi)' if g['source'] == 'agent' else 'acuan (konfigurasi tetap di kode)'}, {g['nodes']} node, {g['relations']} relasi.")
            n4 = g.get("neo4j")
            if n4:
                lines.append(f"Graf tersimpan di Neo4j, ruang nama {n4['namespace']} ({n4['neo4j_nodes']} node, {n4['neo4j_relations']} relasi); "
                             "tahap 6 membaca graf dari sana.")
        lines.append(f"Batasan umum rekomendasi (dari kode): {GENERAL_LIMITS}")
    results = state.get("agent_results") or {}
    observed = []                                                            # id observasi agen tahap gerbang ini pada alur ini
    for stage in STAGE_OF_POINT[point]:
        for a in ag.STAGE_AGENTS[stage]:
            if a not in results:
                continue
            for r in (results[a].get("phases") or {a: results[a]}).values():       # Analytics: satu teks per fase
                observed += r.get("observations") or []
                lines.append(_agent_text(r))
                if r.get("recommendations"):
                    lines.append(f"Rekomendasi {_name(r)} yang diterima kode (utuh, belum ditinjau manusia):{_recommendation_text(r)}")
                # program pengembangan sudah ada di rekomendasi individu di atas; berkasnya hanya salinan per karyawan
                if r.get("program_file") and r.get("phase") == "retention":
                    lines.append(f"Program retensi per karyawan {_name(r)} (diterima pemeriksa kode, belum ditinjau manusia):{_program_text(r['program_file'])}")
    if observed and state.get("memory_path"):
        texts = {e["id"]: e for e in Memory(state["memory_path"]).observations()}
        shown = [f"\n- [{i}] {texts[i]['agent']}/{texts[i]['dataset']}: {texts[i]['text']}" for i in observed if i in texts]
        lines.append("Observasi agen pada alur ini (ditulis agen, belum diverifikasi, tidak mengikat; bila setuju, tuliskan sebagai entri memori):"
                     + "".join(shown))
    # tanpa batas total agar rekomendasi tampil utuh; laporan agen sudah dipotong per agen
    return "\n\n".join(lines)
