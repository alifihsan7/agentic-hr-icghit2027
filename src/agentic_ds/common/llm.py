"""Klien model bahasa untuk semua agen: endpoint berformat OpenAI lewat LLM_BASE_URL, LLM_API_KEY, LLM_MODEL.

Mencoba ulang galat sementara, menegakkan anggaran panggilan dan token, dan menulis jejak JSONL. Kunci API tidak pernah ditulis ke jejak."""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from agentic_ds import config

class BudgetExceeded(RuntimeError):
    """Batas panggilan atau token yang ditetapkan pemanggil sudah tercapai."""


class QuotaExceeded(RuntimeError):
    """Penyedia tetap menolak karena kuota (429, RESOURCE_EXHAUSTED, atau petunjuk "reset after") setelah semua percobaan ulang."""


class ServiceUnavailable(RuntimeError):
    """Penyedia tetap gagal karena layanan (5xx, mis. 503 kapasitas model penuh) setelah semua percobaan ulang."""


class AccessDenied(RuntimeError):
    """Penyedia menolak akses secara tetap (kunci tidak sah, layanan akun dinonaktifkan); tidak dicoba ulang."""


ACCESS_DENIED = re.compile(r"has been disabled|violation of (?:the )?terms|account (?:has been )?(?:suspended|banned)|"
                           r"invalid[ _]api[ _]key|incorrect api key", re.I)


@dataclass
class Budget:
    """Anggaran diperiksa sebelum tiap panggilan, jadi panggilan terakhir dapat melewati `max_tokens`."""
    max_calls: Optional[int] = None
    max_tokens: Optional[int] = None
    calls: int = 0
    tokens: int = 0

    def check(self):
        if self.max_calls is not None and self.calls >= self.max_calls:
            raise BudgetExceeded(f"call limit {self.max_calls} reached")
        if self.max_tokens is not None and self.tokens >= self.max_tokens:
            raise BudgetExceeded(f"token limit {self.max_tokens} reached")

    def record(self, tokens: int):
        self.calls += 1
        self.tokens += tokens or 0


@dataclass
class Tool:
    """Alat untuk pemanggilan fungsi; `parameters` adalah JSON Schema (huruf kecil, mis. "object", "string")."""
    name: str
    description: str
    parameters: dict
    func: Callable[..., Any]


@dataclass
class Response:
    text: str = ""
    tool_calls: list = field(default_factory=list)      # [{"name": ..., "args": {...}}]
    input_tokens: int = 0
    output_tokens: int = 0
    raw: Any = None


TRANSIENT_TYPES = ("APITimeoutError", "APIConnectionError", "TimeoutError", "ConnectionError")   # openai membungkus galat httpx ke dua yang pertama


def _is_transient(e: Exception) -> bool:
    """Kuota, 5xx, atau gangguan jaringan (timeout, koneksi putus)."""
    if any(c.__name__ in TRANSIENT_TYPES for c in type(e).__mro__):
        return True
    code = getattr(e, "code", None) or getattr(e, "status_code", None)
    status = str(getattr(e, "status", "") or "")
    text = str(e)
    return code in (429, 500, 502, 503, 504) or status in ("RESOURCE_EXHAUSTED", "UNAVAILABLE", "INTERNAL") \
        or "429" in text or "RESOURCE_EXHAUSTED" in text or "503" in text


def _is_access_denied(e: Exception) -> bool:
    """Penolakan tetap. Kode 403 saja tidak cukup: proxy seperti 9Router juga membungkus kuota sementara sebagai "503 HTTP 403 (reset after ...)"."""
    code = getattr(e, "code", None) or getattr(e, "status_code", None)
    return code == 401 or (ACCESS_DENIED.search(str(e)) is not None and _delay_from_error(e) is None)


def _is_quota(e: Exception) -> bool:
    """Galat sementara karena kuota; galat sementara lainnya dianggap layanan tidak tersedia."""
    code = getattr(e, "code", None) or getattr(e, "status_code", None)
    text = str(e)
    return code == 429 or str(getattr(e, "status", "") or "") == "RESOURCE_EXHAUSTED" or "429" in text         or "RESOURCE_EXHAUSTED" in text or _delay_from_error(e) is not None


def _delay_from_error(e: Exception, cap: float = 180.0) -> Optional[float]:
    """Sebagian proxy (mis. 9Router) menyebut kapan kuota pulih ("reset after 1m 46s"); backoff biasa terlalu pendek untuk itu."""
    m = re.search(r"reset after (?:(\d+)\s*m)?\s*(?:(\d+)\s*s)?", str(e))
    if not m or not (m.group(1) or m.group(2)):
        return None
    return min(cap, int(m.group(1) or 0) * 60 + int(m.group(2) or 0) + 2.0)


def find_setting(name: str) -> Optional[str]:
    """Nilai dari lingkungan, lalu `.env` di direktori kerja, lalu `.env` di akar repositori; nilai kosong dianggap belum diisi."""
    if os.environ.get(name):
        return os.environ[name]
    from dotenv import dotenv_values
    for env_file in (Path.cwd() / ".env", config.ROOT / ".env"):
        if env_file.exists():
            value = dotenv_values(env_file).get(name)
            if value:
                return value
    return None


class Provider:
    """Kelas dasar; subkelas mengimplementasikan `_call`."""
    name = "base"

    def __init__(self, model: str, budget: Optional[Budget] = None, trace: Optional[str | Path] = None,
                 max_attempts: int = 4, sleep: Callable[[float], None] = time.sleep):
        self.model = model
        self.budget = budget or Budget()
        self.trace = Path(trace) if trace else None
        self.max_attempts = max_attempts
        self._sleep = sleep
        if self.trace:
            self.trace.parent.mkdir(parents=True, exist_ok=True)

    def generate(self, prompt: str, *, system: Optional[str] = None, json_schema: Optional[dict] = None,
                 temperature: float = 0.4, tools: Optional[list[Tool]] = None, label: str = "") -> Response:
        self.budget.check()
        start = time.time()
        last_error = None
        for attempt in range(1, self.max_attempts + 1):
            try:
                response = self._call(prompt, system, json_schema, temperature, tools)
                self.budget.record(response.input_tokens + response.output_tokens)
                self._log(label, prompt, response, start, attempt, None)
                return response
            except Exception as e:                                           # noqa: BLE001
                last_error = e
                if _is_access_denied(e) or not _is_transient(e) or attempt == self.max_attempts:
                    break
                self._sleep(_delay_from_error(e) or min(60.0, 2 ** attempt + random.random()))
        self.budget.record(0)
        self._log(label, prompt, Response(), start, attempt, last_error)
        if _is_access_denied(last_error):
            raise AccessDenied(f"{self.name}: access denied by the provider (not retried): {last_error}") from last_error
        if _is_transient(last_error) and _is_quota(last_error):
            raise QuotaExceeded(f"{self.name}: quota exhausted after {attempt} attempts: {last_error}") from last_error
        if _is_transient(last_error):
            raise ServiceUnavailable(f"{self.name}: service unavailable after {attempt} attempts: {last_error}") from last_error
        raise last_error

    def run_tools(self, response: Response, tools: list[Tool]) -> list[dict]:
        """Menjalankan alat yang diminta; galat alat dikembalikan sebagai `error` agar model dapat memperbaikinya."""
        by_name = {t.name: t for t in tools}
        out = []
        for call in response.tool_calls:
            tool = by_name.get(call["name"])
            if tool is None:
                out.append({**call, "error": f"unknown tool: {call['name']}"})
                continue
            try:
                out.append({**call, "result": tool.func(**call["args"])})
            except Exception as e:                                           # noqa: BLE001
                out.append({**call, "error": f"{type(e).__name__}: {e}"})
        return out

    def _call(self, prompt, system, json_schema, temperature, tools) -> Response:
        raise NotImplementedError

    def _log(self, label, prompt, response: Response, start, attempt, error):
        if not self.trace:
            return
        row = {
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "provider": self.name, "model": self.model, "label": label,
            "duration_s": round(time.time() - start, 2), "attempt": attempt,
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16], "prompt_head": prompt[:300],
            "input_tokens": response.input_tokens, "output_tokens": response.output_tokens,
            "tool_calls": response.tool_calls, "output_head": (response.text or "")[:300],
            "status": "ok" if error is None else "failed", "error": None if error is None else f"{type(error).__name__}: {str(error)[:200]}",
            "call_number": self.budget.calls, "total_tokens": self.budget.tokens,
        }
        with open(self.trace, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


class OpenAICompatible(Provider):
    """Endpoint berformat OpenAI. Konfigurasi dari argumen atau LLM_BASE_URL, LLM_API_KEY, LLM_MODEL; kunci boleh kosong (server lokal)."""
    name = "openai_compatible"

    def __init__(self, model: Optional[str] = None, base_url: Optional[str] = None, api_key: Optional[str] = None, **kw):
        model = model or find_setting("LLM_MODEL")
        base_url = base_url or find_setting("LLM_BASE_URL")
        if not (model and base_url):
            raise RuntimeError("model or base URL not set (arguments, or LLM_MODEL and LLM_BASE_URL in .env)")
        super().__init__(model, **kw)
        from openai import OpenAI
        self.base_url = base_url
        self._client = OpenAI(base_url=base_url, api_key=api_key or find_setting("LLM_API_KEY") or "no-key",
                              timeout=180, max_retries=0)

    def _call(self, prompt, system, json_schema, temperature, tools) -> Response:
        messages = []
        system_text = system or ""
        if json_schema:
            system_text += ("\n\nReply ONLY with valid JSON that follows this schema, with no other text:\n"
                            + json.dumps(json_schema, ensure_ascii=False))
        if system_text.strip():
            messages.append({"role": "system", "content": system_text.strip()})
        messages.append({"role": "user", "content": prompt})
        kw = dict(model=self.model, messages=messages, temperature=temperature)
        if json_schema:
            kw["response_format"] = {"type": "json_object"}
        if tools:
            kw["tools"] = [{"type": "function", "function": {"name": t.name, "description": t.description,
                                                              "parameters": t.parameters or {"type": "object", "properties": {}}}}
                           for t in tools]
            kw["tool_choice"] = "auto"
        r = self._client.chat.completions.create(**kw)
        message = r.choices[0].message
        calls = []
        for c in (getattr(message, "tool_calls", None) or []):
            try:
                args = json.loads(c.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            calls.append({"name": c.function.name, "args": args})
        usage = getattr(r, "usage", None)
        return Response(text=message.content or "", tool_calls=calls, raw=r,
                        input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                        output_tokens=getattr(usage, "completion_tokens", 0) or 0)


def model_settings(model: Optional[str] = None) -> tuple[str, str]:
    """(LLM_BASE_URL, model atau LLM_MODEL) dari lingkungan atau `.env`; galat menyebut nama yang belum diisi."""
    values = {"LLM_BASE_URL": find_setting("LLM_BASE_URL"), "LLM_MODEL": model or find_setting("LLM_MODEL")}
    missing = [name for name, value in values.items() if not value]
    if missing:
        raise RuntimeError(f"{', '.join(missing)} is not set (.env)")
    return values["LLM_BASE_URL"], values["LLM_MODEL"]
