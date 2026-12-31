r"""Menjalankan orkestrator dari baris perintah; berhenti di gerbang dan menanyakan keputusan.

Tanpa agen (tanpa panggilan model):
    python scripts/run_orchestrator.py --hc-kind manual_test          # raw data di data/raw

Dengan agen (BERBAYAR). Tanpa --approve-cost atau --cost-gates hanya rencana yang ditampilkan:
    python scripts/run_orchestrator.py --agents validation knowledge_transformation analytics
    python scripts/run_orchestrator.py --agents all --cost-gates --sqlite outputs/checkpoint.sqlite

Mulai dari data terkunci putaran kedua (tahap 3 tidak dijalankan):
    python scripts/run_orchestrator.py --mode from_locked --locked-dir outputs/locked/<thread> --agents analytics --approve-cost

Keputusan Human Cooperate dicatat di --hc-log. Gunakan --hc-kind manual_test untuk uji alur supaya tidak tercampur dengan keputusan runtime."""
import argparse
import json
import sys
import uuid

from langgraph.types import Command

from agentic_ds import config
from agentic_ds.common.human_cooperate import DECISION_LABELS, DECISIONS
from agentic_ds.orchestrator import agents as ag
from agentic_ds.orchestrator.graph import build_graph, input_problems, make_checkpointer
from agentic_ds.stages.stage3_enrichment.enrichment import CAREER_PHASES
from agentic_ds.stages.stage6_analytics.retention import CLUSTERS

GATE_STOP_CODE = 3
MEMORY_EXAMPLES = [
    '{"agent":"analytics","dataset":"retention","category":"analytics_model","rule":{"kind":"preferred_model","value":"logistic_regression"},"description":"Skor risiko memakai logistic regression","decision":"accepted"}',
    '{"agent":"kt","dataset":"retention","category":"kt_entity","rule":{"kind":"entity_rejected","column":"WorkLifeBalance"},"description":"Jadikan atribut, bukan entitas","decision":"rejected"}',
]


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--mode", choices=["from_raw", "from_locked"], default="from_raw")
    p.add_argument("--raw-dir", default=str(config.RAW), help="folder raw data dataset utama (bawaan data/raw; tahap 1 dan 2 selalu membacanya)")
    p.add_argument("--locked-dir", help="from_locked: folder CSV terkunci dan manifestnya")
    p.add_argument("--matches-file", default=str(config.MATCHES) if config.MATCHES.is_file() else None,
                   help="tabel padanan O*NET yang dikunci (bawaan data/onet_matches_v1.json); kosong (\"\") = konteks eksternal Enrichment dilewati")
    p.add_argument("--output", default=str(config.OUTPUTS))
    p.add_argument("--hc-log", default=str(config.OUTPUTS / "hc" / "hc_decisions.jsonl"))
    p.add_argument("--hc-kind", choices=["runtime", "manual_test"], default="runtime")
    p.add_argument("--max-rounds", type=int, default=2, help="berapa kali Enrichment boleh berjalan, termasuk karena koreksi di HC1")
    p.add_argument("--sqlite", help="jalur checkpoint SQLite; tanpa ini alur hilang bila berhenti di gerbang")
    p.add_argument("--thread", help="id alur; ulangi id yang sama bersama --sqlite untuk melanjutkan")
    g = p.add_argument_group("agen (berbayar; bawaan tidak ada yang dijalankan)")
    g.add_argument("--agents", nargs="+", choices=[*ag.AGENTS, "all"], default=[])
    g.add_argument("--approve-cost", action="store_true", help="menyetujui batas yang ditampilkan untuk seluruh alur")
    g.add_argument("--cost-gates", action="store_true", help="berhenti sebelum tiap tahap berbayar untuk menyetujui atau mengubah batas")
    g.add_argument("--max-calls", type=int, default=ag.DEFAULT_LIMITS["max_calls"], help="batas panggilan per klien agen")
    g.add_argument("--max-tokens", type=int, default=ag.DEFAULT_LIMITS["max_tokens"], help="batas token per klien agen")
    g.add_argument("--limit", action="append", default=[], metavar="AGENT=CALLS,TOKENS", help="batas khusus satu agen; boleh diulang")
    g.add_argument("--retention-n", type=int, default=ag.DEFAULT_SIZES["retention"], help="karyawan Cluster B+C berisiko tertinggi yang mendapat program retensi di Analytics")
    g.add_argument("--cluster", choices=list(CLUSTERS), help="permintaan HR ke Analytics Retention: hanya cluster ini")
    g.add_argument("--phase", choices=CAREER_PHASES, help="menyempitkan --cluster ke satu fase karier")
    g.add_argument("--memory", action="store_true", help="memori Level 3: agen membaca keputusan manusia; gerbang dapat menulis entri")
    g.add_argument("--memory-path", default=str(config.OUTPUTS / "memory" / "memory.jsonl"))
    g.add_argument("--model", help="nama model (bawaan: LLM_MODEL)")
    return p


def parse_limits(a) -> dict:
    agents = list(ag.AGENTS) if "all" in a.agents else list(dict.fromkeys(a.agents))
    limits = {x: {"max_calls": a.max_calls, "max_tokens": a.max_tokens} for x in agents}
    for item in a.limit:
        name, _, values = item.partition("=")
        calls, _, tokens = values.partition(",")
        if name not in ag.AGENTS or not calls.isdigit() or not tokens.isdigit():
            raise SystemExit(f"--limit must be AGENT=CALLS,TOKENS with AGENT one of {list(ag.AGENTS)}: {item}")
        limits[name] = {"max_calls": int(calls), "max_tokens": int(tokens)}
    return agents, limits


def initial_state(a) -> dict:
    agents, limits = parse_limits(a)
    return {"mode": a.mode, "raw_dir": a.raw_dir, "locked_dir": a.locked_dir, "matches_file": a.matches_file, "output_dir": a.output,
            "hc_log": a.hc_log, "hc_kind": a.hc_kind, "max_rounds": a.max_rounds, "agents": agents, "limits": limits,
            "sizes": {"retention": a.retention_n}, "cost_gates": a.cost_gates, "memory_path": a.memory_path if a.memory else None,
            "hr_request": {"cluster": a.cluster, "phase": a.phase} if a.cluster else None}


def plan_text(state: dict, base_url: str, model: str) -> str:
    lines = ["RENCANA AGEN (belum ada yang dijalankan)", f"  endpoint/model : {base_url} / {model}",
             f"  gerbang biaya  : {'per tahap' if state['cost_gates'] else 'disetujui sekali untuk seluruh alur'}"]
    total_calls = total_tokens = 0
    for stage, names in ag.STAGE_AGENTS.items():
        for name in names:
            if name in state["agents"]:
                size = ag.size_for(state, ag.SIZE_OF[name]) if name in ag.SIZE_OF else 0
                n = ag.loops(name, size, bool(state.get("matches_file")))
                lim = ag.limits_for(state, name)
                total_calls, total_tokens = total_calls + n * lim["max_calls"], total_tokens + n * lim["max_tokens"]
                lines.append(f"  - {stage}: {name} ({lim['max_calls']} panggilan, {lim['max_tokens']} token per loop x {n} loop"
                             + (f", {size} karyawan" if size else "") + ")")
    if state["agents"]:
        lines.append(f"  plafon total   : {total_calls} panggilan, {total_tokens} token (Enrichment: fitur + konteks bila tabel padanan diisi; "
                     "Analytics: Retention, Development, program retensi per blok 30 karyawan, rekomendasi individu Development per blok "
                     "10 karyawan; Enrichment diulang bila HC1 menolak)")
    if state.get("hr_request"):
        r = state["hr_request"]
        lines.append(f"  permintaan HR  : Cluster {r['cluster']}" + (f" {r['phase']}" if r.get("phase") else " (semua fase)"))
    if state.get("memory_path"):
        lines.append(f"  memori L3      : {state['memory_path']}")
    return "\n".join(lines)


def ask_json_lines(ask, show, prompt) -> list:
    out = []
    while True:
        line = ask(prompt).strip()
        if not line:
            return out
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError as e:
            show(f"  JSON tidak valid: {e}")


def answer_cost(v, ask, show) -> dict:
    show(f"\n=== Gerbang biaya {v['stage']} (token terpakai sejauh ini: {v['tokens_used_so_far']})")
    for item in v["plan"]:
        show(f"  {item['agent']}: {item['limits']} per loop, {item['loops']} loop" + (f", {item['size']} karyawan" if "size" in item else ""))
    if v.get("error"):
        show("GALAT: " + v["error"])
    if ask("Setujui biaya tahap ini? (y/n): ").strip().lower() != "y":
        return {"approve": False, "reason": ask("Alasan: ").strip()}
    answer = {"approve": True}
    change = ask('Ubah batas? JSON {"limits": {...}, "sizes": {...}} atau kosong: ').strip()
    if change:
        try:
            answer.update(json.loads(change))
        except json.JSONDecodeError as e:
            show(f"  JSON tidak valid, batas tidak diubah: {e}")
    return answer


def answer_hc(v, ask, show) -> dict:
    show(f"\n=== {v['point']}: {v['question']}\n{v['summary']}")
    if v.get("error"):
        show("GALAT: " + v["error"])
    options = v.get("options") or [{"decision": d, "label": DECISION_LABELS[d], "help": "", "available": True} for d in DECISIONS]
    for o in options:
        show(f"  {o['decision']} = {o['label']}: {o['help']}" + ("" if o["available"] else f" (tidak tersedia: {o.get('note', '')})"))
    if v.get("waiting_note"):
        show("  " + v["waiting_note"])
    decision = ask(f"Keputusan ({'/'.join(o['decision'] for o in options if o['available'])}): ").strip()
    answer = {"decision": decision, "reason": ask("Catatan (wajib kecuali approve; untuk rework jadi catatan koreksi agen): ").strip()}
    if v["point"] == "HC1" and decision == "revise" and v.get("feature_proposals"):
        for f in v["feature_proposals"]:
            show(f"  fitur {f['name']}: {f['formula']} | {f['theory']} | pemeriksaan: {(v.get('feature_checks') or {}).get(f['name'])}")
        line = ask("Fitur yang dipakai (nama dipisah koma, kosong = tidak ada): ").strip()
        answer["features"] = [x.strip() for x in line.split(",") if x.strip()]
    if v["point"] == "HC1" and decision == "revise" and (v.get("context") or {}).get("records"):
        for r in v["context"]["records"]:
            show(f"  konteks {r['department']}|{r['job_role']}: {r['occupation_code']} {r['occupation_title']} | tren {r['market_trend']} | "
                 f"kompetensi {', '.join(c['item'] for c in r['key_competencies'])} | lanjutan {', '.join(c['item'] for c in r['typical_next_roles'])}")
        line = ask("Pasangan konteks yang ditolak (Departemen|Jabatan dipisah koma, kosong = tidak ada): ").strip()
        rejected = [x.strip() for x in line.split(",") if x.strip()]
        if rejected:
            answer["context_rejected"] = rejected
    if v["point"] == "HC2" and decision == "rework" and v.get("phases"):
        line = ask(f"Fase yang direvisi agen ({', '.join(v['phases'])}; dipisah koma, kosong = semua): ").strip()
        if line:
            answer["phases"] = [x.strip() for x in line.split(",") if x.strip()]
    for e in v.get("memory_entries") or []:
        show(f"  memori aktif [{e['id']}] {e['agent']}/{e['dataset']}: {e['description']} {e['rule']}")
    show("Memori (opsional), satu JSON per baris, kosong = selesai. Contoh:\n  " + "\n  ".join(MEMORY_EXAMPLES))
    memory = ask_json_lines(ask, show, "Entri memori: ")
    if memory:
        answer["memory"] = memory
    if v.get("memory_entries"):
        revoke = ask_json_lines(ask, show, 'Cabut entri {"id","reason"}: ')
        if revoke:
            answer["memory_revoke"] = revoke
    return answer


def saved_position(graph, cfg):
    """Posisi thread di checkpoint: ("gate", isi gerbang), ("node", nama node yang belum selesai, mis. karena galat),
    ("finished", None), atau ("new", None) bila thread belum pernah dijalankan."""
    snap = graph.get_state(cfg)
    for task in snap.tasks:
        if task.interrupts:
            return "gate", task.interrupts[0].value
    if snap.next:
        return "node", snap.next[0]
    return ("finished", None) if snap.values else ("new", None)


def main(argv=None, ask=input, show=print):
    a = build_parser().parse_args(argv)
    state = initial_state(a)
    problems = input_problems(state)
    if problems:
        show("BERHENTI: " + "; ".join(problems))
        return 2
    settings = None
    if state["agents"]:
        from agentic_ds.common.llm import model_settings

        base_url, model = model_settings(a.model)
        show(plan_text(state, base_url, model))
        if not (a.approve_cost or a.cost_gates):
            show("\nBERHENTI: ini hanya rencana. Tambahkan --approve-cost (setujui sekali) atau --cost-gates (setujui per tahap).")
            return 0
        settings = ag.AgentSettings(client_factory=ag.real_client_factory(base_url, model))
    saver = make_checkpointer(a.sqlite)
    graph = build_graph(settings, checkpointer=saver)
    thread = a.thread or uuid.uuid4().hex[:8]
    cfg = {"configurable": {"thread_id": thread}}
    try:
        position, detail = saved_position(graph, cfg) if a.thread and a.sqlite else ("new", None)
        if position == "finished":
            show(f"BERHENTI: thread {thread} sudah selesai; pakai id thread baru untuk alur baru.")
            return 2
        if position == "gate":
            show(f"Melanjutkan thread {thread} dari gerbang {detail['point']}.")
            result = {"__interrupt__": [type("Pending", (), {"value": detail})]}
        elif position == "node":                                 # node berhenti karena galat: diulang dari checkpoint terakhir
            show(f"Melanjutkan thread {thread} dari node {detail} (sebelumnya berhenti sebelum selesai).")
            result = graph.invoke(None, config=cfg)
        else:
            show(f"thread: {thread}" + (f" | checkpoint: {a.sqlite}" if a.sqlite else " | tanpa --sqlite alur tidak tersimpan"))
            result = graph.invoke(state, config=cfg)
        while "__interrupt__" in result:
            v = result["__interrupt__"][0].value
            try:
                answer = answer_cost(v, ask, show) if v["point"] == "cost" else answer_hc(v, ask, show)
            except EOFError:
                show(f"\nBERHENTI di gerbang {v['point']}: tidak ada masukan interaktif, jadi tidak ada keputusan yang dicatat."
                     + (f" Lanjutkan dengan --thread {thread} --sqlite {a.sqlite}." if a.sqlite else " Alur tidak tersimpan (tanpa --sqlite)."))
                return GATE_STOP_CODE
            result = graph.invoke(Command(resume=answer), config=cfg)
        show(f"\nStatus akhir: {result.get('status')} | catatan HC: {result.get('hc_ids')}")
        for line in result.get("log", []):
            show(" - " + line)
        locked = (result.get("files") or {}).get("locked_dir")
        if locked:
            show(f"Data terkunci alur ini: {locked} (pindahkan sendiri ke data/manifests bila diterima)")
        return 0
    except Exception:
        show(f"\nGALAT di thread {thread}; hasil node yang sudah selesai tetap di checkpoint."
             + (f" Setelah penyebabnya diatasi, lanjutkan dengan --thread {thread} --sqlite {a.sqlite} (hanya node yang galat diulang)."
                if a.sqlite else " Alur tidak tersimpan (tanpa --sqlite), jadi tidak dapat dilanjutkan."))
        raise
    finally:
        connection = getattr(saver, "conn", None)                # SQLite: tutup agar berkas tidak terkunci (Windows)
        if connection is not None:
            connection.close()


if __name__ == "__main__":
    sys.exit(main())
