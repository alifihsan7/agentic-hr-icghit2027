"""Pemotongan teks yang selalu bertanda; teks tidak pernah dipotong diam-diam."""

TOOL_MARKER = "[truncated by tool; original length {n} characters]"


def truncate_marked(text, limit: int, marker: str = TOOL_MARKER) -> str:
    """Teks utuh bila panjangnya <= `limit`; selain itu `limit` karakter pertama ditambah `…` dan `marker` ({n} = panjang asli)."""
    s = "" if text is None else str(text)
    return s if len(s) <= limit else f"{s[:limit]}…{marker.format(n=len(s))}"
