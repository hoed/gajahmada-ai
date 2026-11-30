"""
fka/prompts.chat as an *instruction resource* (Release 2.6, additive).

`fka/prompts.chat` (CC0-1.0) is a corpus of **prompts only** (`act`, `prompt`, `for_devs`, `type`,
`contributor`). It contains no assistant responses, so it is NEVER emitted as SFT data. It is used to:
  1. discover instruction patterns (persona/role prompts, output-format constraints),
  2. classify instructions by conversational intent (this module's classifier),
  3. seed conversational *evaluation* cases (prompt + machine-checkable constraints, no gold answer),
  4. feed a curated pool that humans can later complete with real responses (`sft_ready=false`).

SFT-ready records come only from `datasets/conversational/curated_sft_seed.jsonl` (hand-written
responses, provenance + license on every row) or from future human-completed pool entries.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional

from gajahmada_ai.conversation.intents import ConversationIntentClassifier, detect_language

DATASET_ID = "fka/prompts.chat"
DATASET_LICENSE = "cc0-1.0"
PINNED_REVISION = "bac07e1fb14ece2b309260a7cafbd22ec32b1921"
DOWNLOAD_URL = f"https://huggingface.co/datasets/{DATASET_ID}/resolve/{PINNED_REVISION}/prompts.csv"

_PERSONA_RE = re.compile(r"\b(i want you to act as|act as|you are (a|an)|imagine you are|saya ingin kamu bertindak sebagai|anggap kamu)\b", re.I)
_FORMAT_CONSTRAINTS = {
    "reply_only": re.compile(r"\b(only (reply|respond|answer)|reply only|respond only|just (reply|respond))\b", re.I),
    "no_explanations": re.compile(r"\b(do not|don't|never) (write|provide|add|give)? ?(any )?explanations?\b", re.I),
    "wait_for_input": re.compile(r"\b(my first (request|sentence|command|question)|wait for my|i will (give|provide|tell))\b", re.I),
    "language_specified": re.compile(r"\b(in (english|indonesian|spanish|french|german|chinese)|dalam bahasa)\b", re.I),
    "code_block": re.compile(r"\b(code block|inside a unique code block|```)", re.I),
    "step_by_step": re.compile(r"\bstep[- ]by[- ]step\b", re.I),
}

_classifier = ConversationIntentClassifier()


def iter_prompts_csv(path: str | Path) -> Iterator[Dict[str, str]]:
    csv.field_size_limit(10**8)
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if (row.get("prompt") or "").strip():
                yield row


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def analyze_prompt(row: Dict[str, str], source_sha256: str = "") -> Dict[str, Any]:
    """Classify one prompts.chat row. The row stays prompt-only (`sft_ready=False`)."""
    prompt = (row.get("prompt") or "").strip()
    act = (row.get("act") or "").strip()
    constraints = [name for name, rx in _FORMAT_CONSTRAINTS.items() if rx.search(prompt)]
    is_persona = bool(_PERSONA_RE.search(prompt[:400]))
    # The classifier looks at the user-facing ask, not at a long persona preamble.
    probe = act if is_persona and act else prompt[:300]
    res = _classifier.classify(probe)
    uid = hashlib.sha256(f"{act}\n{prompt}".encode()).hexdigest()[:16]
    return {
        "id": f"pchat-{uid}",
        "act": act,
        "instruction": prompt,
        "language": detect_language(prompt[:500]),
        "intent_hint": res.intent.value,
        "is_persona_prompt": is_persona,
        "for_devs": str(row.get("for_devs", "")).strip().upper() == "TRUE",
        "prompt_type": (row.get("type") or "TEXT").strip().upper(),
        "constraints": constraints,
        "completeness": "prompt_only",
        "sft_ready": False,
        "response": None,
        "provenance": {
            "dataset": DATASET_ID,
            "revision": PINNED_REVISION,
            "license": DATASET_LICENSE,
            "source_file": "prompts.csv",
            "source_sha256": source_sha256,
            "contributor": (row.get("contributor") or "").strip() or None,
        },
    }


def build_instruction_pool(
    rows: Iterable[Dict[str, str]], source_sha256: str = "", text_only: bool = True, max_chars: int = 4000
) -> List[Dict[str, Any]]:
    out, seen = [], set()
    for row in rows:
        rec = analyze_prompt(row, source_sha256)
        if text_only and rec["prompt_type"] != "TEXT":
            continue
        if len(rec["instruction"]) > max_chars or rec["id"] in seen:
            continue
        seen.add(rec["id"])
        out.append(rec)
    return out


def build_eval_cases(pool: List[Dict[str, Any]], per_bucket: int = 5) -> List[Dict[str, Any]]:
    """Prompt-only evaluation cases: checks are constraints (format/language), never gold answers."""
    buckets: Dict[tuple, List[Dict[str, Any]]] = {}
    for rec in pool:
        buckets.setdefault((rec["language"], rec["intent_hint"]), []).append(rec)
    cases = []
    for (lang, intent), recs in sorted(buckets.items()):
        for rec in sorted(recs, key=lambda r: r["id"])[:per_bucket]:
            cases.append({
                "case_id": f"eval-{rec['id']}",
                "language": lang,
                "intent_hint": intent,
                "prompt": rec["instruction"][:1200],
                "checks": {
                    "non_empty": True,
                    "language_match": lang,
                    "respects_constraints": rec["constraints"],
                    "no_fabricated_sources": True,
                },
                "provenance": rec["provenance"],
            })
    return cases


def summarize_pool(pool: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "records": len(pool),
        "by_intent": dict(Counter(r["intent_hint"] for r in pool)),
        "by_language": dict(Counter(r["language"] for r in pool)),
        "persona_prompts": sum(1 for r in pool if r["is_persona_prompt"]),
        "for_devs": sum(1 for r in pool if r["for_devs"]),
        "constraint_counts": dict(Counter(c for r in pool for c in r["constraints"])),
        "sft_ready": sum(1 for r in pool if r["sft_ready"]),
    }


def load_curated_seed(path: str | Path = "datasets/conversational/curated_sft_seed.jsonl") -> List[Dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def validate_sft_record(rec: Dict[str, Any]) -> List[str]:
    """Return a list of problems; empty means the record may enter an SFT mix."""
    problems = []
    msgs = rec.get("messages") or []
    if not msgs or msgs[-1].get("role") != "assistant" or not str(msgs[-1].get("content", "")).strip():
        problems.append("missing_assistant_response")  # prompt-only records are rejected here
    if not rec.get("license"):
        problems.append("missing_license")
    if not (rec.get("provenance") or rec.get("source")):
        problems.append("missing_provenance")
    return problems


def write_jsonl(path: str | Path, rows: Iterable[Dict[str, Any]]) -> int:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n
