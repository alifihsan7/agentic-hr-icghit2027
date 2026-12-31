"""Membaca halaman web publik untuk agen: hanya domain yang diizinkan (termasuk pengalihan), tanpa mengirim data pengguna.

Halaman disimpan ke `cache_dir` bersama tanggal ambilnya, agar isi yang dibaca agen dapat diaudit."""
from __future__ import annotations

import hashlib
import json
import socket
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import urlparse

USER_AGENT = "agentic-ds-hr-analytics/0.1 (research prototype)"


class PageError(RuntimeError):
    """Halaman tidak dapat dibaca; `reason` singkat untuk jejak agen dan tampilan HC1."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def domain_allowed(url: str, allowed_domains) -> bool:
    """https dan host sama dengan, atau subdomain dari, salah satu domain yang diizinkan."""
    p = urlparse(url)
    host = (p.hostname or "").lower()
    return p.scheme == "https" and any(host == d or host.endswith("." + d) for d in allowed_domains)


def _default_opener(request, timeout):
    return urllib.request.urlopen(request, timeout=timeout)


def fetch(url: str, allowed_domains, cache_dir=None, timeout: int = 30, opener: Optional[Callable] = None) -> dict:
    """{"url", "final_url", "html", "retrieved_date", "from_cache"}. PageError bila domain tidak diizinkan, HTTP bukan 200,
    pengalihan keluar domain, atau jaringan gagal. `opener(request, timeout)` dapat diganti uji."""
    if not domain_allowed(url, allowed_domains):
        raise PageError(f"domain not allowed: {url}")
    cache = Path(cache_dir) / f"{hashlib.sha256(url.encode('utf-8')).hexdigest()[:16]}.json" if cache_dir else None
    if cache is not None and cache.is_file():
        saved = json.loads(cache.read_text(encoding="utf-8"))
        return {**saved, "from_cache": True}
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with (opener or _default_opener)(request, timeout) as response:
            status, final_url = getattr(response, "status", 200), response.geturl()
            charset = response.headers.get_content_charset() or "utf-8"
            body = response.read()
    except urllib.error.HTTPError as e:
        raise PageError(f"HTTP {e.code}") from e
    except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError) as e:
        raise PageError(f"unreachable: {type(e).__name__}") from e
    if status != 200:
        raise PageError(f"HTTP {status}")
    if not domain_allowed(final_url, allowed_domains):
        raise PageError(f"redirected outside the allowed domains: {final_url}")
    page = {"url": url, "final_url": final_url, "html": body.decode(charset, errors="replace"), "retrieved_date": time.strftime("%Y-%m-%d")}
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(page, ensure_ascii=False), encoding="utf-8")
    return {**page, "from_cache": False}
