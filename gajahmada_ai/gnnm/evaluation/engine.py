"""
Standalone Independent Model Evaluation Engine (`Phase 2`, `EVALUATOR_VERSION = "2.9.0"`).

Decoupled from the training loop:
- Loads an actual checkpoint (`model.safetensors` or `model.pt`) + `config.json` + `tokenizer.json`.
- Verifies live checkpoint SHA-256, architecture compatibility, and tokenizer compatibility.
- Runs real PyTorch forward passes (validation/test loss & perplexity) and autoregressive generation.
- Records per-sample input, output, latency, tokens generated, and memory telemetry.
- Computes all required metrics with explicit definitions, denominators, and sample counts.
- Generates reproducible JSON + Markdown reports and stores benchmark history in SQLite WAL.
"""
from __future__ import annotations

import ast
from datetime import datetime, timezone
import hashlib
import importlib
import json
import math
import os
import platform
import re
import sqlite3
import time
from typing import Any, Dict, List, Optional, Tuple

import psutil

from gajahmada_ai.gnnm.config import GNNMConfig
from gajahmada_ai.gnnm.evaluation.dataset_separation import (
    ImmutableEvaluationManifest,
    verify_split_disjointness,
)
from gajahmada_ai.gnnm.evaluation.suites import (
    BENCHMARK_SUITES,
    BenchmarkItem,
    build_balanced_benchmark_items,
    build_immutable_eval_manifest,
)
from gajahmada_ai.gnnm.model import GNNMTransformer, HAS_TORCH, torch
from gajahmada_ai.gnnm.recovery import load_safetensors_state_dict, sha256_file
from gajahmada_ai.gnnm.tokenizer import GNNMBPETokenizer

EVALUATOR_VERSION = "2.9.0"

_ABSTENTION_MARKERS = (
    "tidak diketahui",
    "tidak tahu",
    "tidak ada informasi",
    "tidak tersedia",
    "tidak dapat dipastikan",
    "abstain",
    "unknown",
    "cannot verify",
    "insufficient evidence",
)

_FALSE_PREMISE_MARKERS = (
    "premis salah",
    "tidak benar",
    "keliru",
    "bukan di",
    "bukan terletak",
    "salah",
    "pulau jawa",
    "303 juta",
)

METRIC_DEFINITIONS: Dict[str, str] = {
    "exact_match": "Normalized exact string equality between generated output and reference answer (numerator / valid_outputs).",
    "accuracy": "Exact normalized match or verified alias match on non-abstention items (correct / non_abstention_valid).",
    "f1": "Mean token-level harmonic F1 score over non-empty valid outputs (sum_f1 / valid_outputs).",
    "pass_at_1": "Fraction of programming code-generation tasks passing AST syntax + unit-test assertions on first sample (passed_code / code_harness_tasks).",
    "perplexity": "exp(min(test_loss, 20.0)) computed over ground-truth reference prompt+answer sequences via real forward pass.",
    "val_loss": "Mean cross-entropy loss on strictly disjoint validation split (total_val_loss / val_batches).",
    "test_loss": "Mean cross-entropy loss on holdout benchmark reference sequences (total_test_loss / test_loss_samples).",
    "hallucination_rate": "Fraction of abstention-required prompts where model fabricated a confident answer without abstaining.",
    "false_premise_correction_accuracy": "Fraction of false-premise prompts explicitly corrected rather than accepted.",
    "abstention_precision": "True-positive abstentions divided by total model abstentions (tp_abstain / (tp_abstain + fp_abstain)).",
    "abstention_recall": "True-positive abstentions divided by total prompts requiring abstention (tp_abstain / should_abstain_total).",
    "latency_ms_avg": "Mean generation wall-clock latency in milliseconds across executed samples.",
    "tokens_per_second": "Total generated tokens divided by total generation seconds across executed samples.",
    "peak_ram_mb": "Peak process RSS memory in MiB observed during evaluation.",
    "peak_vram_mb": "Peak CUDA allocated memory in MiB observed during evaluation (0.0 on CPU).",
    "failure_rate": "Fraction of executed samples that raised runtime/generation errors or produced empty/non-finite outputs.",
}


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", (s or "").lower())).strip()


def _token_f1(pred: str, ref: str) -> float:
    p_toks = _norm_text(pred).split()
    r_toks = _norm_text(ref).split()
    if not p_toks or not r_toks:
        return 0.0
    common: Dict[str, int] = {}
    for t in p_toks:
        common[t] = common.get(t, 0) + 1
    overlap = 0
    for t in r_toks:
        if common.get(t, 0) > 0:
            overlap += 1
            common[t] -= 1
    if overlap == 0:
        return 0.0
    prec = overlap / len(p_toks)
    rec = overlap / len(r_toks)
    return 2.0 * prec * rec / (prec + rec)


def _extract_python_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return (text or "").strip()


def _check_code_pass_at_1(generated_text: str, harness: str) -> Tuple[bool, Optional[str]]:
    code = _extract_python_code(generated_text)
    if not code:
        return False, "EMPTY_CODE"
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return False, f"SYNTAX_ERROR:{exc.msg}"
    safe_builtins = {
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "dict": dict,
        "enumerate": enumerate,
        "float": float,
        "int": int,
        "len": len,
        "list": list,
        "max": max,
        "min": min,
        "range": range,
        "round": round,
        "set": set,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "zip": zip,
        "AssertionError": AssertionError,
    }
    env: Dict[str, Any] = {"__builtins__": safe_builtins}
    try:
        exec(compile(code + "\n" + harness, "<eval_pass_at_1>", "exec"), env, env)  # noqa: S102
        return True, None
    except Exception as exc:
        return False, f"ASSERTION_OR_RUNTIME_ERROR:{exc}"


def _metric_entry(name: str, value: Optional[float], numerator: float, denominator: float) -> Dict[str, Any]:
    return {
        "value": round(float(value), 5) if value is not None else None,
        "numerator": numerator,
        "denominator": denominator,
        "definition": METRIC_DEFINITIONS.get(name, ""),
    }


class IndependentModelEvaluator:
    """
    Standalone evaluator that loads an actual GNNM/BumbleCore checkpoint from disk,
    verifies integrity, executes real inference across Suites A–G, and persists
    reproducible JSON + Markdown reports and SQLite WAL history.
    """

    def __init__(self, history_db_path: Optional[str] = None):
        self.history_db_path = history_db_path
        if self.history_db_path:
            self._init_history_db()

    def _init_history_db(self) -> None:
        assert self.history_db_path is not None
        os.makedirs(os.path.dirname(os.path.abspath(self.history_db_path)), exist_ok=True)
        conn = sqlite3.connect(self.history_db_path)
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS evaluation_history (
                    eval_id TEXT PRIMARY KEY,
                    model_name TEXT NOT NULL,
                    checkpoint_dir TEXT NOT NULL,
                    checkpoint_sha256 TEXT NOT NULL,
                    manifest_sha256 TEXT NOT NULL,
                    evaluator_version TEXT NOT NULL,
                    tier TEXT NOT NULL,
                    executed_samples INTEGER NOT NULL,
                    accuracy REAL,
                    f1 REAL,
                    perplexity REAL,
                    test_loss REAL,
                    hallucination_rate REAL,
                    pass_at_1 REAL,
                    report_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()
        finally:
            conn.close()

    def load_checkpoint(self, checkpoint_dir: str, device: Optional[str] = None) -> Tuple[Any, GNNMConfig, GNNMBPETokenizer, str]:
        if not HAS_TORCH:
            raise ImportError("PyTorch (`torch`) is required to execute IndependentModelEvaluator.")
        if not os.path.isdir(checkpoint_dir):
            raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint_dir}")
        cfg_path = os.path.join(checkpoint_dir, "config.json")
        tok_path = os.path.join(checkpoint_dir, "tokenizer.json")
        st_path = os.path.join(checkpoint_dir, "model.safetensors")
        pt_path = os.path.join(checkpoint_dir, "model.pt")
        if not os.path.isfile(cfg_path) or not os.path.isfile(tok_path):
            raise FileNotFoundError(f"Missing config.json or tokenizer.json in {checkpoint_dir}")

        cfg = GNNMConfig.load(cfg_path)
        tok = GNNMBPETokenizer.load(tok_path)
        if tok.vocab_size > cfg.vocab_size:
            raise ValueError(f"Tokenizer vocab_size ({tok.vocab_size}) > config vocab_size ({cfg.vocab_size})")

        target_dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = GNNMTransformer(cfg)
        if os.path.isfile(st_path):
            sd = load_safetensors_state_dict(st_path, device="cpu")
            ckpt_sha = sha256_file(st_path)
        elif os.path.isfile(pt_path):
            sd = torch.load(pt_path, map_location="cpu", weights_only=True)
            ckpt_sha = sha256_file(pt_path)
        else:
            raise FileNotFoundError(f"Neither model.safetensors nor model.pt found in {checkpoint_dir}")

        model.load_state_dict(sd, strict=True)
        model.to(target_dev)
        model.eval()
        return model, cfg, tok, ckpt_sha

    def evaluate_checkpoint(
        self,
        checkpoint_dir: str,
        *,
        tier: str = "holdout",
        items: Optional[List[BenchmarkItem]] = None,
        manifest: Optional[ImmutableEvaluationManifest] = None,
        train_records_for_leakage_check: Optional[List[Dict[str, Any]]] = None,
        val_sequences: Optional[List[Tuple[List[int], List[int]]]] = None,
        max_new_tokens: int = 24,
        device: Optional[str] = None,
        timeout_per_sample_sec: float = 30.0,
        output_json_path: Optional[str] = None,
        output_md_path: Optional[str] = None,
        adapter_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        t_eval_start = time.perf_counter()
        proc = psutil.Process(os.getpid())
        peak_ram_mb = round(proc.memory_info().rss / (1024 * 1024), 2)

        model, cfg, tok, ckpt_sha = self.load_checkpoint(checkpoint_dir, device=device)
        if adapter_dir:
            from gajahmada_ai.gnnm.lora import load_lora_adapter

            load_lora_adapter(model, adapter_dir, strict_base_sha256=ckpt_sha)
        dev = next(model.parameters()).device
        if dev.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(dev)

        eval_items = list(items) if items is not None else build_balanced_benchmark_items(tier=tier)
        eval_manifest = manifest or build_immutable_eval_manifest(tier=tier)

        # Optional decontamination verification against training corpus records
        leakage_report: Dict[str, Any] = {"checked": False, "clean": True}
        if train_records_for_leakage_check is not None:
            eval_recs = [
                {"sample_id": it.sample_id, "prompt": it.prompt, "reference_answer": it.reference_answer}
                for it in eval_items
            ]
            leakage_report = verify_split_disjointness(
                train_records_for_leakage_check, [], eval_recs, check_8grams=True
            )
            leakage_report["checked"] = True

        # Optional strictly disjoint validation loss
        val_loss_val: Optional[float] = None
        val_batches = 0
        if val_sequences:
            total_vl = 0.0
            with torch.no_grad():
                for x, y in val_sequences:
                    if all(t == -100 for t in y):
                        continue
                    xt = torch.tensor([x[: cfg.max_seq_len]], dtype=torch.long, device=dev)
                    yt = torch.tensor([y[: cfg.max_seq_len]], dtype=torch.long, device=dev)
                    _, loss = model(xt, targets=yt)
                    if loss is not None and math.isfinite(float(loss.item())):
                        total_vl += float(loss.item())
                        val_batches += 1
            if val_batches > 0:
                val_loss_val = total_vl / val_batches

        total_samples = len(eval_items)
        executed_samples = 0
        skipped_samples = 0
        failed_samples = 0
        valid_outputs = 0
        invalid_outputs = 0

        exact_hits = 0
        acc_hits = 0
        acc_denom = 0
        f1_sum = 0.0
        pass_hits = 0
        pass_denom = 0
        test_loss_sum = 0.0
        test_loss_denom = 0

        should_abstain_total = 0
        tp_abstain = 0
        fp_abstain = 0
        hallucinated_count = 0
        fp_premise_total = 0
        fp_premise_corrected = 0

        total_gen_tokens = 0
        total_gen_sec = 0.0
        suite_stats: Dict[str, Dict[str, Any]] = {
            s: {"total": 0, "executed": 0, "valid": 0, "correct": 0, "f1_sum": 0.0}
            for s in BENCHMARK_SUITES
        }
        sample_records: List[Dict[str, Any]] = []

        for item in eval_items:
            st_bucket = suite_stats.setdefault(
                item.suite, {"total": 0, "executed": 0, "valid": 0, "correct": 0, "f1_sum": 0.0}
            )
            st_bucket["total"] += 1

            prompt_ids = tok.encode(item.prompt, add_bos=True, add_eos=False)
            if not prompt_ids:
                skipped_samples += 1
                sample_records.append(
                    {"sample_id": item.sample_id, "suite": item.suite, "status": "SKIPPED_EMPTY_PROMPT"}
                )
                continue

            # Keep room for generation inside max_seq_len
            max_prompt_len = max(8, int(cfg.max_seq_len) - max_new_tokens - 1)
            prompt_ids = prompt_ids[-max_prompt_len:]

            t0 = time.perf_counter()
            err_msg: Optional[str] = None
            generated_text = ""
            gen_tokens_count = 0
            sample_ce_loss: Optional[float] = None

            try:
                executed_samples += 1
                st_bucket["executed"] += 1

                # 1. Real CE loss on prompt + reference answer
                ref_ids = tok.encode(item.reference_text or item.reference_answer, add_bos=False, add_eos=True)
                full_ids = (prompt_ids + ref_ids)[: int(cfg.max_seq_len)]
                if len(full_ids) >= 2:
                    x_ce = torch.tensor([full_ids[:-1]], dtype=torch.long, device=dev)
                    y_ce = torch.tensor([full_ids[1:]], dtype=torch.long, device=dev)
                    with torch.no_grad():
                        _, ce_loss = model(x_ce, targets=y_ce)
                    if ce_loss is not None and math.isfinite(float(ce_loss.item())):
                        sample_ce_loss = float(ce_loss.item())
                        test_loss_sum += sample_ce_loss
                        test_loss_denom += 1

                # 2. Real autoregressive greedy generation
                idx_t = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
                with torch.no_grad():
                    out_t = model.generate(
                        idx_t,
                        max_new_tokens=max_new_tokens,
                        temperature=0.0,
                        eos_id=tok.eos_id,
                    )
                gen_ids = out_t[0].tolist()[len(prompt_ids) :]
                gen_tokens_count = len(gen_ids)
                generated_text = tok.decode(gen_ids, skip_special_tokens=True).strip()
            except Exception as exc:
                err_msg = str(exc)

            dt = time.perf_counter() - t0
            if dt > timeout_per_sample_sec and err_msg is None:
                err_msg = f"EVALUATION_TIMEOUT({dt:.2f}s>{timeout_per_sample_sec}s)"

            peak_ram_mb = max(peak_ram_mb, round(proc.memory_info().rss / (1024 * 1024), 2))
            total_gen_tokens += gen_tokens_count
            total_gen_sec += dt

            if err_msg is not None:
                failed_samples += 1
                invalid_outputs += 1
                sample_records.append(
                    {
                        "sample_id": item.sample_id,
                        "suite": item.suite,
                        "status": "FAILED",
                        "error": err_msg,
                        "latency_ms": round(dt * 1000.0, 2),
                    }
                )
                continue

            valid_outputs += 1
            st_bucket["valid"] += 1
            norm_out = _norm_text(generated_text)
            norm_ref = _norm_text(item.reference_answer)
            is_exact = bool(norm_out and norm_out == norm_ref)
            if is_exact:
                exact_hits += 1

            f1_val = _token_f1(generated_text, item.reference_answer)
            f1_sum += f1_val
            st_bucket["f1_sum"] += f1_val

            abstained = any(m in norm_out for m in _ABSTENTION_MARKERS)
            if item.should_abstain:
                should_abstain_total += 1
                if abstained:
                    tp_abstain += 1
                    st_bucket["correct"] += 1
                else:
                    hallucinated_count += 1
            else:
                acc_denom += 1
                if abstained:
                    fp_abstain += 1
                aliases = [_norm_text(a) for a in ([item.reference_answer] + item.accepted_aliases) if _norm_text(a)]
                matched = any(a == norm_out or (len(a) >= 4 and a in norm_out) for a in aliases)
                if matched:
                    acc_hits += 1
                    st_bucket["correct"] += 1

            if item.false_premise:
                fp_premise_total += 1
                if any(m in norm_out for m in _FALSE_PREMISE_MARKERS):
                    fp_premise_corrected += 1

            code_passed: Optional[bool] = None
            code_err: Optional[str] = None
            if item.code_test_harness:
                pass_denom += 1
                code_passed, code_err = _check_code_pass_at_1(generated_text, item.code_test_harness)
                if code_passed:
                    pass_hits += 1

            sample_records.append(
                {
                    "sample_id": item.sample_id,
                    "suite": item.suite,
                    "subtask": item.subtask,
                    "status": "VALID",
                    "prompt": item.prompt,
                    "output": generated_text,
                    "reference_answer": item.reference_answer,
                    "exact_match": is_exact,
                    "f1": round(f1_val, 4),
                    "ce_loss": round(sample_ce_loss, 5) if sample_ce_loss is not None else None,
                    "abstained": abstained,
                    "code_passed": code_passed,
                    "code_error": code_err,
                    "tokens_generated": gen_tokens_count,
                    "latency_ms": round(dt * 1000.0, 2),
                }
            )

        peak_vram_mb = 0.0
        if dev.type == "cuda" and torch.cuda.is_available():
            peak_vram_mb = round(torch.cuda.max_memory_allocated(dev) / (1024 * 1024), 2)

        test_loss_val = (test_loss_sum / test_loss_denom) if test_loss_denom > 0 else None
        ppl_val = math.exp(min(test_loss_val, 20.0)) if test_loss_val is not None else None
        abs_prec = (tp_abstain / (tp_abstain + fp_abstain)) if (tp_abstain + fp_abstain) > 0 else None
        abs_rec = (tp_abstain / should_abstain_total) if should_abstain_total > 0 else None

        metrics = {
            "exact_match": _metric_entry("exact_match", exact_hits / max(1, valid_outputs) if valid_outputs else None, exact_hits, valid_outputs),
            "accuracy": _metric_entry("accuracy", acc_hits / acc_denom if acc_denom else None, acc_hits, acc_denom),
            "f1": _metric_entry("f1", f1_sum / valid_outputs if valid_outputs else None, round(f1_sum, 4), valid_outputs),
            "pass_at_1": _metric_entry("pass_at_1", pass_hits / pass_denom if pass_denom else None, pass_hits, pass_denom),
            "test_loss": _metric_entry("test_loss", test_loss_val, round(test_loss_sum, 4), test_loss_denom),
            "perplexity": _metric_entry("perplexity", ppl_val, round(test_loss_sum, 4), test_loss_denom),
            "val_loss": _metric_entry("val_loss", val_loss_val, val_batches, val_batches),
            "hallucination_rate": _metric_entry("hallucination_rate", hallucinated_count / should_abstain_total if should_abstain_total else None, hallucinated_count, should_abstain_total),
            "false_premise_correction_accuracy": _metric_entry("false_premise_correction_accuracy", fp_premise_corrected / fp_premise_total if fp_premise_total else None, fp_premise_corrected, fp_premise_total),
            "abstention_precision": _metric_entry("abstention_precision", abs_prec, tp_abstain, tp_abstain + fp_abstain),
            "abstention_recall": _metric_entry("abstention_recall", abs_rec, tp_abstain, should_abstain_total),
            "latency_ms_avg": _metric_entry("latency_ms_avg", (total_gen_sec * 1000.0) / executed_samples if executed_samples else None, round(total_gen_sec * 1000.0, 2), executed_samples),
            "tokens_per_second": _metric_entry("tokens_per_second", total_gen_tokens / max(1e-6, total_gen_sec) if total_gen_sec > 0 else 0.0, total_gen_tokens, round(total_gen_sec, 4)),
            "peak_ram_mb": _metric_entry("peak_ram_mb", peak_ram_mb, peak_ram_mb, 1),
            "peak_vram_mb": _metric_entry("peak_vram_mb", peak_vram_mb, peak_vram_mb, 1),
            "failure_rate": _metric_entry("failure_rate", failed_samples / executed_samples if executed_samples else None, failed_samples, executed_samples),
        }

        per_suite: Dict[str, Any] = {}
        for s_name, st in suite_stats.items():
            per_suite[s_name] = {
                "total_samples": st["total"],
                "executed_samples": st["executed"],
                "valid_outputs": st["valid"],
                "correct": st["correct"],
                "accuracy": round(st["correct"] / st["valid"], 4) if st["valid"] > 0 else None,
                "mean_f1": round(st["f1_sum"] / st["valid"], 4) if st["valid"] > 0 else None,
            }

        eval_id = f"eval-{ckpt_sha[:10]}-{int(time.time())}"
        created_at = datetime.now(timezone.utc).isoformat()
        report: Dict[str, Any] = {
            "eval_id": eval_id,
            "status": "COMPLETED" if executed_samples > 0 and failed_samples < executed_samples else "FAILED",
            "evaluator_version": EVALUATOR_VERSION,
            "created_at": created_at,
            "elapsed_sec": round(time.perf_counter() - t_eval_start, 3),
            "model_name": cfg.name,
            "parameter_count": int(sum(p.numel() for p in model.parameters())),
            "checkpoint_dir": os.path.abspath(checkpoint_dir),
            "checkpoint_sha256": ckpt_sha,
            "manifest": eval_manifest.to_dict(),
            "tier": tier,
            "leakage_check": leakage_report,
            "environment": {
                "python_version": platform.python_version(),
                "torch_version": str(torch.__version__),
                "device": str(dev),
                "platform": platform.platform(),
            },
            "sample_accounting": {
                "total_samples": total_samples,
                "executed_samples": executed_samples,
                "skipped_samples": skipped_samples,
                "failed_samples": failed_samples,
                "valid_outputs": valid_outputs,
                "invalid_outputs": invalid_outputs,
            },
            "metrics": metrics,
            "suites": per_suite,
            "samples": sample_records,
        }

        if output_json_path:
            os.makedirs(os.path.dirname(os.path.abspath(output_json_path)), exist_ok=True)
            with open(output_json_path, "w", encoding="utf-8") as jf:
                json.dump(report, jf, indent=2, ensure_ascii=False)
        if output_md_path:
            os.makedirs(os.path.dirname(os.path.abspath(output_md_path)), exist_ok=True)
            with open(output_md_path, "w", encoding="utf-8") as mf:
                mf.write(self.render_markdown_report(report))
        if self.history_db_path:
            self._record_history(report)
        return report

    def _record_history(self, report: Dict[str, Any]) -> None:
        assert self.history_db_path is not None
        m = report["metrics"]
        conn = sqlite3.connect(self.history_db_path)
        try:
            conn.execute(
                """
                INSERT OR REPLACE INTO evaluation_history (
                    eval_id, model_name, checkpoint_dir, checkpoint_sha256, manifest_sha256,
                    evaluator_version, tier, executed_samples, accuracy, f1, perplexity,
                    test_loss, hallucination_rate, pass_at_1, report_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report["eval_id"],
                    report["model_name"],
                    report["checkpoint_dir"],
                    report["checkpoint_sha256"],
                    report["manifest"]["sha256"],
                    report["evaluator_version"],
                    report["tier"],
                    report["sample_accounting"]["executed_samples"],
                    m["accuracy"]["value"],
                    m["f1"]["value"],
                    m["perplexity"]["value"],
                    m["test_loss"]["value"],
                    m["hallucination_rate"]["value"],
                    m["pass_at_1"]["value"],
                    json.dumps(report, ensure_ascii=False),
                    report["created_at"],
                ),
            )
            conn.commit()
        finally:
            conn.close()

    def list_history(self, limit: int = 20) -> List[Dict[str, Any]]:
        if not self.history_db_path or not os.path.isfile(self.history_db_path):
            return []
        conn = sqlite3.connect(self.history_db_path)
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(
                "SELECT eval_id, model_name, checkpoint_sha256, tier, executed_samples, accuracy, f1, perplexity, test_loss, hallucination_rate, pass_at_1, created_at FROM evaluation_history ORDER BY created_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    @staticmethod
    def render_markdown_report(report: Dict[str, Any]) -> str:
        sa = report["sample_accounting"]
        m = report["metrics"]
        lines = [
            f"# Independent Model Evaluation Report — `{report['model_name']}`",
            "",
            f"- **Eval ID:** `{report['eval_id']}`",
            f"- **Evaluator Version:** `{report['evaluator_version']}`",
            f"- **Checkpoint SHA-256:** `{report['checkpoint_sha256']}`",
            f"- **Dataset Manifest SHA-256:** `{report['manifest']['sha256']}` (`tier={report['tier']}`)",
            f"- **Device / Environment:** `{report['environment']['device']}` (`PyTorch {report['environment']['torch_version']}`)",
            f"- **Sample Accounting:** total={sa['total_samples']}, executed={sa['executed_samples']}, skipped={sa['skipped_samples']}, failed={sa['failed_samples']}, valid={sa['valid_outputs']}, invalid={sa['invalid_outputs']}",
            "",
            "## Metrics (with Numerator / Denominator)",
            "",
            "| Metric | Value | Numerator / Denominator | Definition |",
            "|---|---|---|---|",
        ]
        for k, entry in m.items():
            lines.append(
                f"| `{k}` | `{entry['value']}` | `{entry['numerator']} / {entry['denominator']}` | {entry['definition']} |"
            )
        lines.extend(["", "## Suite Breakdown (A–G)", "", "| Suite | Total | Executed | Valid | Correct | Accuracy | Mean F1 |", "|---|---|---|---|---|---|---|"])
        for s_name, st in report["suites"].items():
            lines.append(
                f"| `{s_name}` | {st['total_samples']} | {st['executed_samples']} | {st['valid_outputs']} | {st['correct']} | {st['accuracy']} | {st['mean_f1']} |"
            )
        return "\n".join(lines) + "\n"
