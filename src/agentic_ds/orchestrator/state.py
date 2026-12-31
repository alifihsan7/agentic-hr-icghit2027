"""State yang mengalir antar node orkestrator; hanya tipe sederhana agar dapat disimpan checkpointer."""
import operator
from typing import Annotated, Optional, TypedDict

MODES = ("from_raw", "from_locked")


class PipelineState(TypedDict, total=False):
    # masukan
    mode: str                          # from_raw: semua tahap dari raw data; from_locked: mulai dari data terkunci putaran kedua
    raw_dir: str
    matches_file: Optional[str]        # tabel padanan O*NET yang dikunci; None = fase konteks Enrichment dilewati
    output_dir: str
    locked_dir: Optional[str]          # from_locked: folder berisi CSV terkunci dan manifestnya
    agents: list                       # nama agen yang dijalankan (lihat agents.AGENTS); kosong = tanpa model
    sizes: dict                        # {"retention": n}: karyawan sampel untuk fase program Enrichment
    limits: dict                       # {agen: {"max_calls", "max_tokens"}}; dapat diubah manusia di gerbang biaya
    cost_gates: bool                   # True = berhenti sebelum tiap tahap berbayar untuk persetujuan batas; False = batas disetujui sekali saat alur dimulai
    hc_kind: str                       # jenis catatan Human Cooperate: runtime atau manual_test
    hc_log: str
    memory_path: Optional[str]         # None = memori Level 3 tidak dipakai
    hr_request: Optional[dict]         # {"cluster", "phase"} untuk Analytics Retention
    max_rounds: int                    # batas putaran Enrichment di HC1 (putaran pertama + koreksi); koreksi HC2 dibatasi sisa batas agen Analytics

    # hasil antar node
    round: int
    files: dict                        # kunci berkas (preprocessed, data, feature_proposals, context, feature_spec, locked_dir) -> jalur
    validation: dict                   # ringkasan pemeriksaan deterministik tahap 4
    agent_results: dict                # nama agen -> ringkasan (tipe sederhana)
    proposals: dict                    # usulan yang diputuskan manusia di HC1: {"features": [...]}
    approved: dict                     # keputusan HC1: {"features": [...], "context_rejected": [pasangan]}
    graph: dict                        # graf tahap 5: {"source", "config_file", "namespace" (run_<thread> di Neo4j), "nodes", "relations", "reference_passed", "neo4j"}
    decisions: dict                    # titik -> {"id", "decision", "reason"} terakhir
    hc_ids: Annotated[list, operator.add]
    cost_approvals: Annotated[list, operator.add]
    memory_written: Annotated[list, operator.add]
    memory_revoked: Annotated[list, operator.add]
    log: Annotated[list, operator.add]
    status: str
