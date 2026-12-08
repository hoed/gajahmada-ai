#!/usr/bin/env python3
"""
Provision or update a GajahMada AI Developer Platform Administrator account
in Supabase PostgreSQL (`DATABASE_URL` / `GAJAHMADA_REGISTRY_DATABASE_URL`)
and/or local SQLite WAL (`knowledge_store/gdpacs.db`).

Never hardcodes passwords; reads credentials from CLI flags or environment variables.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_dotenv_if_present() -> None:
    env_path = ROOT / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def main() -> int:
    _load_dotenv_if_present()
    parser = argparse.ArgumentParser(description="Provision GajahMada Developer Portal Admin account.")
    parser.add_argument("--email", default=os.environ.get("GAJAHMADA_BOOTSTRAP_ADMIN_EMAIL", ""))
    parser.add_argument("--password", default=os.environ.get("GAJAHMADA_BOOTSTRAP_ADMIN_PASSWORD", ""))
    parser.add_argument("--display-name", default="GajahMada Administrator")
    parser.add_argument("--target", choices=("auto", "postgres", "sqlite", "both"), default="auto")
    parser.add_argument("--sqlite-path", default=str(ROOT / "knowledge_store" / "gdpacs.db"))
    args = parser.parse_args()

    if not args.email or not args.password:
        print("ERROR: --email and --password (or GAJAHMADA_BOOTSTRAP_ADMIN_EMAIL/PASSWORD) are required.", file=sys.stderr)
        return 2

    from gajahmada_ai.developer import DeveloperPlatformService

    pg_url = (
        os.environ.get("GAJAHMADA_REGISTRY_DATABASE_URL", "").strip()
        or os.environ.get("DATABASE_URL", "").strip()
    )

    targets = []
    if args.target == "auto":
        targets = ["postgres"] if pg_url.startswith(("postgres://", "postgresql://")) else ["sqlite"]
    elif args.target == "both":
        targets = ["postgres", "sqlite"]
    else:
        targets = [args.target]

    exit_code = 0
    for tgt in targets:
        if tgt == "postgres":
            if not pg_url.startswith(("postgres://", "postgresql://")):
                print("SKIP postgres: DATABASE_URL / GAJAHMADA_REGISTRY_DATABASE_URL not set.")
                continue
            try:
                svc = DeveloperPlatformService(db_url=pg_url, require_durable=True)
                res = svc.auth.upsert_admin_account(
                    email=args.email,
                    password=args.password,
                    display_name=args.display_name,
                )
                print(f"POSTGRES OK: action={res['action']} user_id={res['account']['user_id']} email={res['account']['email']} role={res['account']['role']} backend={svc.storage.backend_type}")
            except Exception as exc:
                print(f"POSTGRES ERROR: {exc}", file=sys.stderr)
                exit_code = 1
        elif tgt == "sqlite":
            old_db = os.environ.pop("DATABASE_URL", None)
            old_reg = os.environ.pop("GAJAHMADA_REGISTRY_DATABASE_URL", None)
            try:
                svc = DeveloperPlatformService(db_path=args.sqlite_path, require_durable=False)
                res = svc.auth.upsert_admin_account(
                    email=args.email,
                    password=args.password,
                    display_name=args.display_name,
                )
                print(f"SQLITE OK: action={res['action']} user_id={res['account']['user_id']} email={res['account']['email']} role={res['account']['role']} path={svc.storage.db_path}")
            finally:
                if old_db is not None:
                    os.environ["DATABASE_URL"] = old_db
                if old_reg is not None:
                    os.environ["GAJAHMADA_REGISTRY_DATABASE_URL"] = old_reg

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
