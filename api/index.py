"""
Vercel Serverless Function Entrypoint (`api/index.py`).

Re-exports the FastAPI ASGI `app` from `main.py` using Vercel's modern
zero-config Python runtime layout (avoiding legacy `@vercel/python` `builds`
`vc_handler` incompatibilities).
"""
from main import app  # noqa: F401
