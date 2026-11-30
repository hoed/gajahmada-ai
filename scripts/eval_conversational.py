#!/usr/bin/env python3
"""
Conversational evaluation harness (Release 2.6). Runs the real `/ai/chat` endpoint in-process.

Configurations compared (each case replayed turn-by-turn; only the last turn is scored):
  legacy_fallback        response_style=legacy, no native model        (behaviour before this upgrade)
  conv_fallback          conversational,        no native model        (updated, rule/knowledge fallback only)
  conv_native_poor       conversational,        simulated early-stage native output (incoherent text)
  legacy_native_poor     legacy,                simulated early-stage native output
  conv_no_retrieval      conversational,        retrieval disabled for every intent
  conv_native_real       conversational,        REAL BumbleCore via inference gateway   (--gateway-url)
  legacy_native_real     legacy,                REAL BumbleCore via inference gateway   (--gateway-url)

Heuristic scorers (see gajahmada_ai/conversation/evaluation.py) — proxies, not human judgments.
Usage:
  python3 scripts/eval_conversational.py --out datasets/conversational/generated/eval_report.json
  .venv312/bin/python scripts/eval_conversational.py --gateway-url http://127.0.0.1:8099 --gateway-key KEY --only conv_native_real,legacy_native_real
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

POOR_NATIVE_TEXT = (
    "untuk dan di bawah yang dapato oleh yang lebih dari negara di atas yang dapat dan juga dalam bahasa "
    "sebagai dalam bahasa dan satu dan juga ada di wilayah di mana"
)


def make_poor_backend():
    from gajahmada_ai.neural.interfaces import GenerationResult

    meta = SimpleNamespace(backend_type="gajahmada-native", model_id="GNNM-BumbleCore-300M(sim-early)", is_loaded=True)

    class Poor:
        metadata = meta

        def health(self):
            return {"neural_inference_active": True, "backend": "gajahmada-native", "model_id": meta.model_id}

        def generate(self, prompt, context="", max_tokens=256, temperature=0.7, **kw):
            return GenerationResult(
                text=POOR_NATIVE_TEXT, backend_name="gajahmada-native", model_id=meta.model_id, neural_used=True,
                tokens_generated=28, latency_ms=1.0,
            )

    return Poor()


def configure(server, cfg: str, args) -> None:
    from gajahmada_ai.conversation import intents

    router = server.cognitive_pipeline.model_router
    # reset
    for k, v in list(intents.STRATEGIES.items()):
        intents.STRATEGIES[k] = dataclasses.replace(v, use_knowledge=ORIG[k].use_knowledge)
    router.get_active_neural_backend = lambda: None

    if "native_poor" in cfg:
        poor = make_poor_backend()
        router.get_active_neural_backend = lambda: poor
        router.route_generation = lambda prompt, context="", task_type="general", max_tokens=256, temperature=0.7: poor.generate(prompt, context)
    elif "native_real" in cfg:
        gb = router.gateway_backend
        gb._raw_url, gb._api_key = args.gateway_url, args.gateway_key
        if not gb.load_model():
            raise SystemExit(f"Gateway not reachable: {gb.health()['reason_unavailable']}")
        router.get_active_neural_backend = lambda: gb
        router.route_generation = lambda prompt, context="", task_type="general", max_tokens=256, temperature=0.7: gb.generate(
            prompt=prompt, context=context, max_tokens=max_tokens, temperature=temperature
        )
    if cfg == "conv_no_retrieval":
        for k, v in list(intents.STRATEGIES.items()):
            intents.STRATEGIES[k] = dataclasses.replace(v, use_knowledge=False)


def run_config(server, client, cfg: str, args):
    from gajahmada_ai.conversation.evaluation import CASES, aggregate, score_case

    style = "legacy" if cfg.startswith("legacy") else "conversational"
    configure(server, cfg, args)
    results = []
    for case in CASES:
        sid = f"eval-{cfg}-{case.case_id}-{int(time.time())}"
        data, t0 = {}, time.time()
        history = []
        for turn in case.turns:
            payload = {"prompt": turn, "max_tokens": args.max_tokens, "response_style": style, "session_id": sid}
            r = client.post("/ai/chat", json=payload)
            data = r.json() if r.status_code == 200 else {"response": f"[HTTP {r.status_code}]"}
            history.append({"turn": turn, "response": data.get("response", "")})
        checks = score_case(case, data)
        results.append({
            "case_id": case.case_id, "category": case.category, "question": case.turns[-1][:120],
            "response": data.get("response", ""), "intent": data.get("intent"), "answer_origin": data.get("answer_origin"),
            "native_inference_ran": (data.get("capabilities_used") or {}).get("neural_used_in_this_call"),
            "native_output_accepted": (data.get("capabilities_used") or {}).get("native_output_accepted"),
            "latency_s": round(time.time() - t0, 2), "checks": checks,
        })
    cats = {}
    for r in results:
        cats.setdefault(r["category"], []).append(r)
    return {"config": cfg, "overall": aggregate(results), "by_category": {c: aggregate(v) for c, v in cats.items()},
            "native_ran_cases": sum(1 for r in results if r["native_inference_ran"]),
            "native_accepted_cases": sum(1 for r in results if r["native_output_accepted"]),
            "mean_latency_s": round(sum(r["latency_s"] for r in results) / len(results), 2), "cases": results}


ORIG = {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "datasets/conversational/generated/eval_report.json"))
    ap.add_argument("--only", default="legacy_fallback,conv_fallback,legacy_native_poor,conv_native_poor,conv_no_retrieval")
    ap.add_argument("--gateway-url", default=os.environ.get("GAJAHMADA_INFERENCE_URL", ""))
    ap.add_argument("--gateway-key", default=os.environ.get("GAJAHMADA_INFERENCE_KEY", ""))
    ap.add_argument("--max-tokens", type=int, default=64)
    args = ap.parse_args()

    from fastapi.testclient import TestClient

    from gajahmada_ai.api import server
    from gajahmada_ai.conversation import intents

    ORIG.update(intents.STRATEGIES)
    server.ensure_initialized()
    client = TestClient(server.app)
    reports = [run_config(server, client, cfg.strip(), args) for cfg in args.only.split(",") if cfg.strip()]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(reports, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"{'config':22} {'relev':>6} {'natur':>6} {'instr':>6} {'ctx':>6} {'honest':>7} {'prov':>6} {'native_ran/accepted':>20} {'lat(s)':>7}")
    for r in reports:
        o = r["overall"]
        print(f"{r['config']:22} {o['relevance']:6.2f} {o['naturalness']:6.2f} {o['instruction']:6.2f} {o['context']:6.2f} "
              f"{o['honesty']:7.2f} {o['provenance']:6.2f} {str(r['native_ran_cases'])+'/'+str(r['native_accepted_cases']):>20} {r['mean_latency_s']:7.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
