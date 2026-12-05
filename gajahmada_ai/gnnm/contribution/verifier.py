"""
Federated Contribution Protocol — 6-Gate Checkpoint Verifier (`gajahmada_ai/gnnm/contribution/verifier.py`).

Every contributor checkpoint targeting `Hoedhud/GNNM_bumblecore_300m` MUST pass all 6 gates:
  1. Parameter count == 303,350,784 (unique trainable parameters, accounting for tied embeddings)
  2. Live SHA-256 matches submitted `sha256`
  3. `global_step` > current `global_step` on Hugging Face
  4. `val_loss` < current `val_loss` on Hugging Face (finite, > 0)
  5. Safetensors parity: all 24-layer BumbleCore-300M tensor keys & shapes match exact spec
  6. Training provenance: architecture fields match `configs/bumblecore_300m.yaml` (only hyperparams may vary)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import hmac
import importlib
import json
import logging
import math
import os
import re
import struct
from typing import Any, Callable, Dict, List, Optional, Tuple

import yaml

from gajahmada_ai.gnnm.contribution.config import ContributionConfig, DEFAULT_REPO_ID
from gajahmada_ai.gnnm.contribution.storage import ContributionStorage

logger = logging.getLogger(__name__)

EXPECTED_300M_PARAMS = 303_350_784
_TIED_LM_HEAD_PARAMS = 32_000 * 1024  # 32,768,000

_EXPECTED_ARCH = {
    "vocab_size": 32000,
    "d_model": 1024,
    "n_layers": 24,
    "n_heads": 16,
    "n_kv_heads": 4,
    "d_ff": 2816,
    "max_seq_len": 2048,
    "tie_embeddings": True,
}

_ALLOWED_ARCH_ALIASES = {
    "architecture_type": ("dense",),
    "family": ("BUMBLECORE",),
    "name": ("GNNM-BumbleCore-300M",),
}


@dataclass
class VerificationResult:
    contribution_id: str
    passed: bool
    gates: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    rejection_reason: Optional[str] = None
    hf_baseline: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _find_weight_file(checkpoint_dir: str) -> Optional[str]:
    for fname in ("model.safetensors", "model.pt"):
        p = os.path.join(checkpoint_dir, fname)
        if os.path.isfile(p):
            return p
    return None


def _read_safetensors_shapes(path: str) -> Dict[str, Tuple[int, ...]]:
    """
    Read tensor shapes from a `.safetensors` file.
    Uses `safetensors.safe_open` when installed, with a strict binary header fallback.
    """
    try:
        st = importlib.import_module("safetensors")
        shapes: Dict[str, Tuple[int, ...]] = {}
        with st.safe_open(path, framework="pt", device="cpu") as f:
            for k in f.keys():
                slice_obj = f.get_slice(k)
                shapes[k] = tuple(int(d) for d in slice_obj.get_shape())
        return shapes
    except Exception:
        pass

    with open(path, "rb") as f:
        header_len_bytes = f.read(8)
        if len(header_len_bytes) != 8:
            raise ValueError("Invalid safetensors file: truncated header length.")
        header_len = struct.unpack("<Q", header_len_bytes)[0]
        if header_len <= 0 or header_len > 64 * 1024 * 1024:
            raise ValueError(f"Invalid safetensors header length: {header_len}")
        header = json.loads(f.read(header_len).decode("utf-8"))

    shapes_fb: Dict[str, Tuple[int, ...]] = {}
    for k, v in header.items():
        if k == "__metadata__" or not isinstance(v, dict):
            continue
        shapes_fb[k] = tuple(int(d) for d in (v.get("shape") or ()))
    return shapes_fb


def _expected_300m_tensor_shapes() -> Dict[str, Tuple[int, ...]]:
    exp: Dict[str, Tuple[int, ...]] = {
        "token_emb.weight": (32000, 1024),
        "final_norm.weight": (1024,),
    }
    for i in range(24):
        exp[f"layers.{i}.attn_norm.weight"] = (1024,)
        exp[f"layers.{i}.attn.w_q.weight"] = (1024, 1024)
        exp[f"layers.{i}.attn.w_k.weight"] = (256, 1024)
        exp[f"layers.{i}.attn.w_v.weight"] = (256, 1024)
        exp[f"layers.{i}.attn.w_o.weight"] = (1024, 1024)
        exp[f"layers.{i}.ffn_norm.weight"] = (1024,)
        exp[f"layers.{i}.ffn.w_gate.weight"] = (2816, 1024)
        exp[f"layers.{i}.ffn.w_up.weight"] = (2816, 1024)
        exp[f"layers.{i}.ffn.w_down.weight"] = (1024, 2816)
    return exp


def _count_unique_params_from_shapes(shapes: Dict[str, Tuple[int, ...]]) -> int:
    total = 0
    for shape in shapes.values():
        n = 1
        for dim in shape:
            n *= int(dim)
        total += n
    if "token_emb.weight" in shapes and "lm_head.weight" in shapes:
        if shapes["lm_head.weight"] == shapes["token_emb.weight"]:
            total -= _TIED_LM_HEAD_PARAMS
    return total


def _parse_hf_stats_from_text(readme_text: str, manifest_json: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    step = 0
    val_loss = 999.0
    if isinstance(manifest_json, dict):
        prov = manifest_json.get("training_provenance") or {}
        if prov.get("global_step") is not None:
            step = int(prov["global_step"])
        if prov.get("val_loss") is not None:
            val_loss = float(prov["val_loss"])
    if readme_text:
        m_step = re.search(r"(?i)global[_\s]+step[`:\s=|]+([\d,]+)", readme_text)
        if m_step:
            step = max(step, int(m_step.group(1).replace(",", "")))
        m_loss = re.search(r"(?i)val(?:idation)?[_\s]+loss[`:\s=|]+([0-9]+(?:\.[0-9]+)?)", readme_text)
        if m_loss:
            parsed_loss = float(m_loss.group(1))
            if parsed_loss > 0:
                val_loss = parsed_loss
    return {"global_step": step, "val_loss": val_loss}


class ContributionVerifier:
    """Six-gate cryptographic, structural, and provenance verifier for BumbleCore-300M contributions."""

    def __init__(
        self,
        *,
        storage: Optional[ContributionStorage] = None,
        config: Optional[ContributionConfig] = None,
        hf_stats_fetcher: Optional[Callable[[str], Dict[str, Any]]] = None,
    ):
        self.config = config or ContributionConfig.from_env()
        self.storage = storage or ContributionStorage(self.config.db_path)
        self._hf_stats_fetcher = hf_stats_fetcher

    def fetch_hf_baseline(self, repo_id: Optional[str] = None) -> Dict[str, Any]:
        target_repo = repo_id or self.config.repo_id or DEFAULT_REPO_ID
        if self._hf_stats_fetcher is not None:
            return self._hf_stats_fetcher(target_repo)

        readme_text = ""
        manifest_data: Optional[Dict[str, Any]] = None
        try:
            hf_hub = importlib.import_module("huggingface_hub")
            api = hf_hub.HfApi()
            info = api.model_info(target_repo)
            card_data = getattr(info, "card_data", None)
            if card_data and hasattr(card_data, "to_dict"):
                cd = card_data.to_dict()
                if cd.get("global_step") is not None and cd.get("val_loss") is not None:
                    return {"global_step": int(cd["global_step"]), "val_loss": float(cd["val_loss"])}
            try:
                readme_path = hf_hub.hf_hub_download(repo_id=target_repo, filename="README.md")
                with open(readme_path, "r", encoding="utf-8") as f:
                    readme_text = f.read()
            except Exception:
                pass
            try:
                man_path = hf_hub.hf_hub_download(repo_id=target_repo, filename="artifact_manifest.json")
                with open(man_path, "r", encoding="utf-8") as f:
                    manifest_data = json.load(f)
            except Exception:
                pass
        except Exception as exc:
            logger.warning("contribution.verifier hf_hub lookup fallback (%s): %s", target_repo, exc)
            try:
                httpx = importlib.import_module("httpx")
                with httpx.Client(timeout=10.0, follow_redirects=True) as client:
                    r_man = client.get(f"https://huggingface.co/{target_repo}/raw/main/artifact_manifest.json")
                    if r_man.status_code == 200:
                        manifest_data = r_man.json()
                    r_rm = client.get(f"https://huggingface.co/{target_repo}/raw/main/README.md")
                    if r_rm.status_code == 200:
                        readme_text = r_rm.text
            except Exception:
                pass

        return _parse_hf_stats_from_text(readme_text, manifest_data)

    # ── Gate 1 ────────────────────────────────────────────────────────────────
    def verify_parameter_count(self, checkpoint_dir: str) -> Dict[str, Any]:
        weight_path = _find_weight_file(checkpoint_dir)
        if not weight_path:
            return {"passed": False, "reason": "No model.safetensors or model.pt found in checkpoint directory."}
        if weight_path.endswith(".safetensors"):
            try:
                shapes = _read_safetensors_shapes(weight_path)
                count = _count_unique_params_from_shapes(shapes)
            except Exception as exc:
                return {"passed": False, "reason": f"Failed to inspect safetensors parameters: {exc}"}
        else:
            try:
                torch = importlib.import_module("torch")
                raw = torch.load(weight_path, map_location="cpu", weights_only=True)
                sd = raw.get("model_state_dict", raw) if isinstance(raw, dict) else raw
                shapes = {k: tuple(v.shape) for k, v in sd.items() if hasattr(v, "shape")}
                count = _count_unique_params_from_shapes(shapes)
            except Exception as exc:
                return {"passed": False, "reason": f"Failed to inspect model.pt parameters: {exc}"}

        ok = count == EXPECTED_300M_PARAMS
        return {
            "passed": ok,
            "actual_parameters": count,
            "expected_parameters": EXPECTED_300M_PARAMS,
            "reason": None if ok else f"Parameter count mismatch: got {count}, expected {EXPECTED_300M_PARAMS}.",
        }

    # ── Gate 2 ────────────────────────────────────────────────────────────────
    def verify_sha256(self, checkpoint_dir: str, expected_sha256: str) -> Dict[str, Any]:
        weight_path = _find_weight_file(checkpoint_dir)
        if not weight_path:
            return {"passed": False, "reason": "Model weight file missing for SHA-256 verification."}
        actual = _sha256_file(weight_path)
        exp = (expected_sha256 or "").strip().lower()
        ok = bool(exp) and hmac.compare_digest(actual.lower(), exp)
        return {
            "passed": ok,
            "actual_sha256": actual,
            "expected_sha256": exp,
            "reason": None if ok else f"SHA-256 mismatch: actual={actual[:16]}.. expected={exp[:16]}..",
        }

    # ── Gate 3 ────────────────────────────────────────────────────────────────
    def verify_step_improvement(self, global_step: int, hf_baseline: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        base = hf_baseline if hf_baseline is not None else self.fetch_hf_baseline()
        cur_step = int(base.get("global_step") or 0)
        ok = int(global_step) > cur_step
        return {
            "passed": ok,
            "submitted_global_step": int(global_step),
            "hf_current_global_step": cur_step,
            "reason": None if ok else f"global_step ({global_step}) must be > current HF step ({cur_step}).",
        }

    # ── Gate 4 ────────────────────────────────────────────────────────────────
    def verify_loss_improvement(self, val_loss: float, hf_baseline: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        base = hf_baseline if hf_baseline is not None else self.fetch_hf_baseline()
        cur_loss = float(base.get("val_loss") or 999.0)
        sub_loss = float(val_loss)
        ok = math.isfinite(sub_loss) and 0.0 < sub_loss < cur_loss
        return {
            "passed": ok,
            "submitted_val_loss": sub_loss,
            "hf_current_val_loss": cur_loss,
            "reason": None if ok else f"val_loss ({sub_loss}) must be finite, > 0, and < current HF val_loss ({cur_loss}).",
        }

    # ── Gate 5 ────────────────────────────────────────────────────────────────
    def verify_safetensors_parity(self, checkpoint_dir: str) -> Dict[str, Any]:
        st_path = os.path.join(checkpoint_dir, "model.safetensors")
        if not os.path.isfile(st_path):
            return {"passed": False, "reason": "model.safetensors is required for safetensors parity verification."}
        try:
            shapes = _read_safetensors_shapes(st_path)
        except Exception as exc:
            return {"passed": False, "reason": f"Failed to load model.safetensors: {exc}"}

        expected = _expected_300m_tensor_shapes()
        missing = [k for k in expected if k not in shapes]
        mismatched = [
            f"{k}: got {shapes[k]} expected {exp_s}"
            for k, exp_s in expected.items()
            if k in shapes and shapes[k] != exp_s
        ]
        if "lm_head.weight" in shapes and shapes["lm_head.weight"] != (32000, 1024):
            mismatched.append(f"lm_head.weight: got {shapes['lm_head.weight']} expected (32000, 1024)")

        ok = (len(missing) == 0) and (len(mismatched) == 0)
        reason = None
        if missing:
            reason = f"Missing {len(missing)} required tensors (e.g. {missing[:3]})."
        elif mismatched:
            reason = f"Tensor shape mismatch: {mismatched[:3]}"
        return {
            "passed": ok,
            "tensor_count": len(shapes),
            "missing_count": len(missing),
            "mismatched_count": len(mismatched),
            "reason": reason,
        }

    # ── Gate 6 ────────────────────────────────────────────────────────────────
    def verify_training_provenance(self, training_config: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        if not isinstance(training_config, dict) or not training_config:
            return {"passed": False, "reason": "training_config is required and cannot be empty."}

        canonical_arch = dict(_EXPECTED_ARCH)
        if os.path.isfile(self.config.canonical_config_path):
            try:
                with open(self.config.canonical_config_path, "r", encoding="utf-8") as f:
                    raw_yaml = yaml.safe_load(f) or {}
                m_sec = raw_yaml.get("model") or {}
                for k in _EXPECTED_ARCH:
                    if k in m_sec:
                        canonical_arch[k] = m_sec[k]
            except Exception as exc:
                logger.warning("Failed to parse canonical YAML (%s): %s", self.config.canonical_config_path, exc)

        # Support either flat config or nested {"model": {...}} config
        arch_src = training_config.get("model") if isinstance(training_config.get("model"), dict) else training_config
        violations: List[str] = []
        for k, exp_val in canonical_arch.items():
            if k not in arch_src:
                violations.append(f"missing '{k}'")
            elif arch_src[k] != exp_val:
                violations.append(f"'{k}'={arch_src[k]!r} != expected {exp_val!r}")
        for k, allowed in _ALLOWED_ARCH_ALIASES.items():
            if k in arch_src and arch_src[k] not in allowed:
                violations.append(f"'{k}'={arch_src[k]!r} not in {allowed}")

        ok = len(violations) == 0
        return {
            "passed": ok,
            "violations": violations,
            "reason": None if ok else f"Architecture provenance mismatch: {'; '.join(violations[:5])}",
        }

    # ── Combined 6-Gate Runner ────────────────────────────────────────────────
    def verify_all(
        self,
        contribution_id: str,
        *,
        checkpoint_dir: Optional[str] = None,
    ) -> VerificationResult:
        rec = self.storage.get(contribution_id)
        if rec is None:
            return VerificationResult(
                contribution_id=contribution_id,
                passed=False,
                rejection_reason=f"Contribution '{contribution_id}' not found.",
            )

        target_dir = checkpoint_dir or rec.get("upload_path")
        if not target_dir or not os.path.isdir(target_dir):
            return VerificationResult(
                contribution_id=contribution_id,
                passed=False,
                rejection_reason="Uploaded checkpoint directory is missing.",
            )

        hf_base = self.fetch_hf_baseline()
        gates = {
            "parameter_count": self.verify_parameter_count(target_dir),
            "sha256": self.verify_sha256(target_dir, rec.get("sha256", "")),
            "step_improvement": self.verify_step_improvement(int(rec.get("global_step") or 0), hf_baseline=hf_base),
            "loss_improvement": self.verify_loss_improvement(float(rec.get("val_loss") or 999.0), hf_baseline=hf_base),
            "safetensors_parity": self.verify_safetensors_parity(target_dir),
            "training_provenance": self.verify_training_provenance(rec.get("training_config")),
        }

        failed_reasons = [g["reason"] for g in gates.values() if not g.get("passed") and g.get("reason")]
        passed = all(bool(g.get("passed")) for g in gates.values())
        return VerificationResult(
            contribution_id=contribution_id,
            passed=passed,
            gates=gates,
            rejection_reason="; ".join(failed_reasons) if failed_reasons else None,
            hf_baseline=hf_base,
            metadata={
                "hf_username": rec.get("hf_username"),
                "global_step": rec.get("global_step"),
                "val_loss": rec.get("val_loss"),
                "tokens_processed": rec.get("tokens_processed"),
                "sha256": rec.get("sha256"),
            },
        )
