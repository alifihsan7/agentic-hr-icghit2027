"""O*NET OnLine (CC BY 4.0) untuk konteks Enrichment: URL dari kode pekerjaan, pengurai halaman ringkasan, dan tren pasar.

Bagian Training & Credentials hanya berisi tautan, jadi pelatihan dan pendidikan dibaca dari Job Zone, Education, dan Knowledge."""
from __future__ import annotations

import html as html_lib
import re

ALLOWED_DOMAINS = ("onetonline.org",)
SUMMARY_URL = "https://www.onetonline.org/link/summary/{code}"
ATTRIBUTION = "O*NET OnLine, U.S. Department of Labor, Employment and Training Administration (CC BY 4.0)"
CODE = re.compile(r"^\d{2}-\d{4}(\.\d{2})?$")
GROWTH_TRENDS = (("Much faster than average", "rising"), ("Faster than average", "rising"), ("Average", "stable"),
                 ("Slower than average", "stable"), ("Little or no change", "stable"), ("Decline", "declining"))
SECTIONS = ("Tasks", "Knowledge", "EssentialSkills", "Education", "JobZone", "WagesEmployment", "RelatedOccupations")


def normalize_code(code: str) -> str:
    """'11-2022' atau '11-2022.00' menjadi '11-2022.00'; ValueError bila bentuknya bukan kode O*NET-SOC."""
    code = str(code).strip()
    if not CODE.match(code):
        raise ValueError(f"not an O*NET-SOC code: {code!r}")
    return code if "." in code else code + ".00"


def summary_url(code: str) -> str:
    return SUMMARY_URL.format(code=normalize_code(code))


def market_trend(projected_growth) -> str:
    """Kategori proyeksi O*NET/BLS ke tren; hanya "Decline" menjadi `declining`, `unclear` bila tidak dikenal."""
    text = str(projected_growth or "").strip()
    return next((trend for prefix, trend in GROWTH_TRENDS if text.startswith(prefix)), "unclear")


def _text(fragment: str) -> str:
    return re.sub(r"\s+", " ", html_lib.unescape(re.sub(r"<[^>]+>", " ", fragment))).strip()


def _section(page: str, section_id: str) -> str:
    start = page.find(f'<div id="{section_id}" class="reportsection">')
    if start < 0:
        return ""
    ends = [i for i in (page.find('<div id="', start + 1), page.find('href="#reportsecmenu"', start)) if i > 0]
    return page[start:min(ends)] if ends else page[start:]


def _items(section: str) -> list[str]:
    return [_text(x) for x in re.findall(r'<div class="order-2 flex-grow-1">(.*?)</div>', section, re.S)]


def _named(section: str) -> list[dict]:
    out = []
    for raw in re.findall(r'<div class="order-2 flex-grow-1">(.*?)</div>', section, re.S):
        m = re.match(r"\s*<b>(.*?)</b>(.*)", raw, re.S)
        if m:
            out.append({"name": _text(m.group(1)), "description": _text(m.group(2)).lstrip("—-– ").strip()})
    return out


def _pairs(section: str) -> dict:
    return {_text(dt): _text(dd) for dt, dd in re.findall(r"<dt[^>]*>(.*?)</dt>\s*<dd[^>]*>(.*?)</dd>", section, re.S)}


def parse_summary(page: str) -> dict:
    """Isi halaman ringkasan O*NET dalam bentuk terstruktur. Bagian yang tidak ada dicatat di `missing`, bukan ditebak."""
    title = re.search(r'<h1[^>]*>\s*<span class="main">(.*?)</span>', page, re.S)
    code = re.search(r'<h1[^>]*>.*?(\d{2}-\d{4}\.\d{2})', page, re.S)
    sections = {s: _section(page, s) for s in SECTIONS}
    education = [{"percent": int(p), "level": _text(level)} for p, level in re.findall(
        r'(\d+)%</span>.*?<div class="flex-grow-1 ms-2">.*?responded:\s*</span>\s*<span>(.*?)</span>', sections["Education"], re.S)]
    if not education:                                            # format kedua O*NET: daftar tanpa persentase ("... for some jobs")
        education = [{"percent": None, "level": _text(level)} for level in re.findall(r"<li[^>]*>(.*?)</li>", sections["Education"], re.S)]
    wages = _pairs(sections["WagesEmployment"])
    growth = next((v for k, v in wages.items() if k.startswith("Projected growth")), None)
    period = next((re.search(r"\((\d{4}-\d{4})\)", k).group(1) for k in wages if k.startswith("Projected growth") and re.search(r"\(\d{4}-\d{4}\)", k)), None)
    related = [{"code": c, "title": _text(t)} for c, t in re.findall(
        r'(\d{2}-\d{4}\.\d{2})</span>\s*<span><a href="[^"]*">(.*?)</a>', sections["RelatedOccupations"], re.S)]
    return {"code": code.group(1) if code else None, "title": _text(title.group(1)) if title else None,
            "tasks": _items(sections["Tasks"]), "knowledge": _named(sections["Knowledge"]), "essential_skills": _named(sections["EssentialSkills"]),
            "education": education, "job_zone": _pairs(sections["JobZone"]), "projected_growth": growth, "projection_period": period,
            "market_trend": market_trend(growth), "related_occupations": related,
            "missing": [s for s, body in sections.items() if not body]}


def page_text(parsed: dict) -> str:
    """Teks isi halaman yang dibaca agen, disusun dari hasil `parse_summary` (tanpa tombol, formulir, atau menu), satu butir per
    baris. Kutipan agen diperiksa terhadap teks ini."""
    lines = [*parsed["tasks"], *(f"{k['name']} — {k['description']}" for k in parsed["knowledge"]),
             *(f"{k['name']} — {k['description']}" for k in parsed["essential_skills"]),
             *(f"{e['percent']}% responded: {e['level']}" if e["percent"] is not None else e["level"] for e in parsed["education"]),
             *(f"Job Zone {k}: {v}" for k, v in parsed["job_zone"].items()),
             *([f"Projected growth ({parsed['projection_period']}): {parsed['projected_growth']}"] if parsed["projected_growth"] else []),
             *(f"Related occupation {r['code']}: {r['title']}" for r in parsed["related_occupations"])]
    return "\n".join(lines)


def quote_in_page(quote: str, text: str) -> bool:
    """Kutipan (minimal 3 kata) ada di dalam satu butir teks halaman, tanpa membedakan huruf besar dan spasi. Kutipan yang
    menyambung dua butir ditolak."""
    q = re.sub(r"\s+", " ", str(quote or "")).strip().lower()
    return len(q.split()) >= 3 and any(q in re.sub(r"\s+", " ", line).lower() for line in str(text).splitlines())
