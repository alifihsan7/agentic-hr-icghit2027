"""Pemeriksa rekomendasi Analytics Agent yang dipakai Retention dan Development.

Rekomendasi ditulis model dalam bahasa Indonesia, jadi pola klaim berbahasa Indonesia; pesan masalah berbahasa Inggris karena
dikirim balik ke model. Pemeriksa ini memeriksa kata dan angka (proksi), bukan makna."""
from __future__ import annotations

import html
import re

import numpy as np

CAUSAL_CLAIM = re.compile(r"\b(menyebabkan|disebabkan|penyebab|memicu|dipicu|pasti)\b", re.I)
RISK_EFFECT_CLAIM = re.compile(r"\b(mencegah|menurunkan|mengurangi|menekan|meningkatkan|memperbesar|memperkecil)\W+(?:\w+\W+){0,3}?"
                               r"(risiko|attrition|turnover|keluar)\b", re.I)                  # HC2-007
NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
NUMBER_TOLERANCE = 0.006
# Batas karakter teks rekomendasi; batasan umum (GENERAL_LIMITS) ditulis kode, jadi agen hanya menulis batasan khusus.
TEXT_LIMITS = {"summary": 160, "action": 120, "reason": 160, "limits": 120, "program_reason": 260}
GENERAL_LIMITS = ("Semua rekomendasi menunjukkan asosiasi pada data historis, bukan sebab, dan tidak menjanjikan promosi. Skor risiko Retention "
                  "adalah skor out-of-fold, bukan prediksi atas karyawan baru. Data tidak memuat minat karyawan.")
HC2_GATE = ("GATE: the analysis direction and recommendations need a human decision (Human Cooperate #2); do not repeat the request and do "
            "not treat it as approved; report the status in the final summary")


class AnalyticsAgentTools:
    """Alat bersama kedua fase Analytics; turunannya menetapkan AGENT, ANALYSIS, `d`, `memory`, `hc2_requests`, `observations`."""
    AGENT = ANALYSIS = None

    def request_hc2(self, summary):
        self.hc2_requests.append(str(summary))
        if not self.d.hc2_approved:
            return {"error": HC2_GATE}
        return {"waiting_for_human": True, "note": "the human records the decision outside the agent"}

    def record_observation(self, text):
        """Observasi agen untuk ditinjau manusia: `unverified`, tidak mengikat, tidak pernah diterapkan."""
        out = self.memory.record_observation(agent=self.AGENT, dataset=self.ANALYSIS, text=str(text))
        self.observations.append(out["id"])
        return out


def cohen_d(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    pooled = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / pooled) if pooled > 0 else 0.0


def unescape_text(x):
    """Entitas HTML (`&amp;`) di teks model menjadi karakter biasa, rekursif. Model kadang menulisnya walau bukti tidak memuatnya."""
    if isinstance(x, str):
        return html.unescape(x)
    if isinstance(x, list):
        return [unescape_text(v) for v in x]
    if isinstance(x, dict):
        return {k: unescape_text(v) for k, v in x.items()}
    return x


def text_values(x) -> str:
    """Semua nilai teks (rekursif) tanpa nama kunci, supaya kunci wajib seperti `evidence_columns` tidak dibaca sebagai kata."""
    if isinstance(x, dict):
        return " ".join(text_values(v) for v in x.values())
    if isinstance(x, (list, tuple)):
        return " ".join(text_values(v) for v in x)
    return "" if x is None else str(x)


def claim_problems(text: str) -> list[str]:
    out = []
    if CAUSAL_CLAIM.search(text):
        out.append("causal or certainty claim (menyebabkan/disebabkan/penyebab/memicu/pasti); the evidence is association only")
    effect = RISK_EFFECT_CLAIM.search(text)
    if effect:
        out.append(f"claimed effect on risk ('{effect.group(0)}'): no action is shown to change exit risk; the evidence is association only")
    return out


def length_problems(summary, recommendations, limits) -> list[str]:
    items = [x for x in recommendations if isinstance(x, dict)] if isinstance(recommendations, list) else []
    parts = [("summary", "summary", summary), ("limits", "limits", limits)] + [
        (f"{k} {i + 1}", k, x.get(k)) for i, x in enumerate(items) for k in ("action", "reason")]
    return [f"{name} has {len(str(text))} characters, above {TEXT_LIMITS[field]}; shorten it and do not repeat numbers given elsewhere"
            for name, field, text in parts if text is not None and len(str(text)) > TEXT_LIMITS[field]]


def unknown_numbers(text: str, legal: set) -> list[str]:
    """Angka di `text` yang tidak ada di `legal` (toleransi pembulatan dua desimal; koma desimal Indonesia dibaca sebagai titik)."""
    return [tok for tok in NUMBER.findall(str(text)) if not any(abs(float(tok.replace(",", ".")) - x) <= NUMBER_TOLERANCE for x in legal)]


def numeric_values(values) -> set:
    return {abs(float(v)) for v in values if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_)) and not np.isnan(v)}
