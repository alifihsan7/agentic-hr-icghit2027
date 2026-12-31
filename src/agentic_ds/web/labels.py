"""Teks tampilan untuk nama kode (agen, tahap, keputusan). Nama kode tetap dipakai sebagai nilai; label hanya untuk mata."""
import re

from agentic_ds.common.human_cooperate import DECISION_LABELS

AGENT_LABELS = {
    "enrichment": "Data Enrichment Agent",
    "validation": "Validation Agent",
    "knowledge_transformation": "Knowledge Transformation Agent",
    "analytics": "Analytics Agent",
}
STAGE_LABELS = {
    "stage3_enrichment": "Tahap 3 · Enrichment",
    "stage4_validation": "Tahap 4 · Validation",
    "stage5_knowledge_transformation": "Tahap 5 · Knowledge Transformation",
    "stage6_analytics": "Tahap 6 · Analytics",
}
# Empat agen menurut proposal, satu per tahap 3-6; Analytics Agent berjalan per fase (Retention, lalu Development).
PHASE_LABELS = {"retention": "fase Retention", "development": "fase Development"}
AGENT_NAMES = {
    "stage3_enrichment": "Data Enrichment Agent",
    "stage4_validation": "Validation Agent",
    "stage5_knowledge_transformation": "Knowledge Transformation Agent",
    "stage6_analytics": "Analytics Agent",
}
# Program retensi (katalog tertutup, HC1-028).
PROGRAM_LABELS = {
    "transparent_compensation": ("Transparansi total kompensasi", "Menjelaskan total imbalan (gaji, kenaikan, saham) secara terbuka, mis. lewat total rewards statement."),
    "individual_flexible_work": ("Pengaturan kerja fleksibel per individu", "Menyesuaikan jadwal dan pola kerja dengan kebutuhan karyawan."),
    "workload_review": ("Tinjauan beban kerja", "Mengurangi lembur dan tugas berprioritas rendah."),
    "manager_strengthening": ("Penguatan kepemimpinan atasan langsung", "Pelatihan atasan agar lebih peduli dan menginspirasi."),
    "achievement_recognition": ("Pengakuan prestasi", "Mengakui capaian karyawan; hanya boleh sebagai program pendamping (HC1-030)."),
    "culture_strengthening": ("Penguatan budaya kerja", "Memperbaiki lingkungan dan budaya kerja."),
}
DEVELOPMENT_PROGRAM_LABELS = {
    "targeted_training": "Pelatihan terarah sesuai posisi",
    "promotion_readiness": "Tinjauan kesiapan promosi",
    "job_rotation": "Rotasi kerja dalam departemen",
    "mentoring": "Mentoring oleh karyawan senior",
    "stretch_assignment": "Penugasan menantang",
    "certification_support": "Dukungan sertifikasi atau pendidikan lanjut",
}
TRAINING_TYPE_LABELS = {
    "technical": "teknis", "certification": "sertifikasi", "leadership": "kepemimpinan", "sales_customer": "penjualan dan layanan pelanggan",
    "regulatory_compliance": "kepatuhan regulasi", "data_digital": "data dan digital",
}
# Nama kolom, nilai kolom, dan istilah Inggris yang ditulis agen di kalimat (tinjauan isi R2, 2026-12-05). Pemeriksa program mewajibkan
# nama kolom di alasan, jadi penggantian hanya saat tampil. Frasa panjang ditulis sebelum frasa pendek yang dikandungnya ("OverTime Yes"
# sebelum "OverTime"), karena regex mencoba alternatif sesuai urutan kamus.
TEXT_LABELS = {
    "OverTime Yes": "lembur", "OverTime No": "tidak lembur", "OverTime": "lembur",
    "BusinessTravel Travel_Frequently": "sering perjalanan dinas", "BusinessTravel Travel_Rarely": "jarang perjalanan dinas",
    "BusinessTravel Non-Travel": "tanpa perjalanan dinas", "BusinessTravel": "perjalanan dinas",
    "work_flexibility_index low": "indeks fleksibilitas kerja rendah", "work_flexibility_index": "indeks fleksibilitas kerja",
    "performance_achievement_index high": "indeks capaian kinerja tinggi", "performance_achievement_index": "indeks capaian kinerja",
    "EnvironmentSatisfaction": "kepuasan lingkungan", "JobSatisfaction": "kepuasan kerja", "RelationshipSatisfaction": "kepuasan hubungan kerja",
    "WorkLifeBalance": "keseimbangan kerja-hidup", "JobInvolvement": "keterlibatan kerja", "YearsWithCurrManager": "tahun bersama manajer saat ini",
    "YearsInCurrentRole": "tahun di peran saat ini", "YearsSinceLastPromotion": "tahun sejak promosi terakhir", "DistanceFromHome": "jarak rumah",
    "MonthlyIncome": "pendapatan bulanan", "StockOptionLevel": "level opsi saham", "PercentSalaryHike": "kenaikan gaji (%)",
    "TrainingTimesLastYear": "pelatihan tahun lalu", "NumCompaniesWorked": "jumlah perusahaan sebelumnya", "JobLevel": "level jabatan",
    "overtime_yes": "lembur", "travels_frequently": "sering perjalanan dinas",
    "promotion readiness review": "tinjauan kesiapan promosi", "readiness review": "tinjauan kesiapan", "targeted training": "pelatihan terarah",
    "job rotation": "rotasi kerja",
}
CODE_LABELS = {**{pid: name for pid, (name, _) in PROGRAM_LABELS.items()}, **DEVELOPMENT_PROGRAM_LABELS, **TRAINING_TYPE_LABELS, **TEXT_LABELS}
_CODE = re.compile(r"\b(" + "|".join(map(re.escape, CODE_LABELS)) + r")\b")
DECIMAL_POINT = re.compile(r"(?<!\d)(?<!\d[.,])(\d+)\.(\d{1,2}|\d{4,})(?!\d|[.,]\d)")    # 0.17 dan 2749.87 -> koma; 1.470 (ribuan) dibiarkan


def readable_text(text):
    """Kode program, jenis pelatihan, nama kolom, dan istilah Inggris di kalimat agen diganti labelnya; desimal bertitik menjadi koma
    (sama dengan `readable` di frontend). Bukan teks dibiarkan."""
    return DECIMAL_POINT.sub(r"\1,\2", _CODE.sub(lambda m: CODE_LABELS[m[1]], text)) if isinstance(text, str) else text


STATUS_LABELS = {
    "finished": "Alur selesai.",
    "stopped_invalid_input": "Masukan tidak sah; alur berhenti di tahap 1.",
    "stopped_raw_data_invalid": "Raw data punya ID ganda atau nilai kosong; alur berhenti di tahap 2.",
    "stopped_locked_mismatch": "Data terkunci tidak cocok dengan manifestnya; alur berhenti.",
    "stopped_locked_missing": "Tidak ada data terkunci yang cocok; alur berhenti.",
    "stopped_lock_failed": "Penguncian data gagal; alur berhenti.",
    "stopped_invalid_matches": "Tabel padanan O*NET tidak cocok dengan pasangan jabatan di data; alur berhenti di tahap 3.",
}

AGENT_FAILED_PREFIX = "stopped_agent_failed_"
MODE_LABELS = {"from_raw": "Raw data", "from_locked": "Data terkunci"}
KIND_LABELS = {"runtime": "Alur sungguhan", "manual_test": "Uji alur"}
# Kunci ringkasan agen yang ditampilkan di kartu hasil per tahap.
SUMMARY_KEYS = ("status", "feature_status", "program_status", "steps", "calls", "tokens", "requested", "recommended", "proposals", "rejected_proposals",
                "phase", "findings", "flagged_employees", "findings_by_category", "passed", "nodes", "relations",
                "models_trained", "clusters_formed", "guardrail_rejections",
                "checker_rejections", "rejected_recommendations", "memory_applied", "program_counts", "error")


def decision_label(decision) -> str:
    return DECISION_LABELS.get(decision, str(decision))


def status_label(status: str) -> str:
    if status in STATUS_LABELS:
        return STATUS_LABELS[status]
    if str(status).startswith("stopped_cost_"):
        return f"Biaya {STAGE_LABELS.get(status.removeprefix('stopped_cost_'), status)} tidak disetujui; alur berhenti."
    if str(status).startswith(AGENT_FAILED_PREFIX):
        stage = status.removeprefix(AGENT_FAILED_PREFIX)
        return (f"Agen di {STAGE_LABELS.get(stage, stage)} gagal (galat, atau layanan model tidak tersedia setelah percobaan ulang); "
                "alur berhenti sebelum tahap berikutnya. Lihat status agen di tab hasil, lalu mulai alur baru setelah penyebabnya diatasi.")
    return str(status)
