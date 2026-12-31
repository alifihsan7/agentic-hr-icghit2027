"""Menjalankan UI web lokal: python -m agentic_ds.web (PYTHONPATH berisi src). Hanya mendengar 127.0.0.1.

Frontend dilayani dari `frontend/dist`; saat mengembangkan, `npm run dev` di `frontend/` meneruskan /api ke server ini."""
import argparse
from pathlib import Path

import uvicorn

from agentic_ds.web.api import create_app

FRONTEND_DIST = Path(__file__).resolve().parents[3] / "frontend" / "dist"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()
    if not (FRONTEND_DIST / "index.html").is_file():
        print(f"Frontend belum dibangun ({FRONTEND_DIST}); hanya API yang tersedia. Jalankan: cd frontend && npm install && npm run build")
    uvicorn.run(create_app(static_dir=FRONTEND_DIST), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
