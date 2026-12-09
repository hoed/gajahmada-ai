"""
Automatic Hardware Inspector & Adaptive Training Configuration
(`gajahmada_ai/gnnm/shared_knowledge/hardware.py`).

Refuses to run training on serverless runtimes (VERCEL=1).
Automatically adapts batch size, gradient accumulation, sequence length,
precision, and workers to actual CPU / CUDA hardware.
"""
from __future__ import annotations

import importlib
import importlib.util
import os
import shutil
from typing import Any, Dict


def inspect_training_hardware(work_dir: str = ".") -> Dict[str, Any]:
    is_vercel = os.environ.get("VERCEL", "").strip() == "1"
    cpu_cores = os.cpu_count() or 1
    disk = shutil.disk_usage(os.path.abspath(work_dir))
    disk_free_gb = round(disk.free / (1024 ** 3), 2)

    ram_total_gb = 0.0
    ram_avail_gb = 0.0
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            mem = {}
            for line in f:
                parts = line.split(":")
                if len(parts) == 2:
                    mem[parts[0].strip()] = int(parts[1].strip().split()[0])
            ram_total_gb = round(mem.get("MemTotal", 0) / (1024 ** 2), 2)
            ram_avail_gb = round(mem.get("MemAvailable", 0) / (1024 ** 2), 2)
    except Exception:
        pass

    torch_avail = importlib.util.find_spec("torch") is not None
    cuda_avail = False
    gpu_name = None
    vram_gb = 0.0
    backend = "unavailable"
    if torch_avail:
        torch = importlib.import_module("torch")

        cuda_avail = bool(torch.cuda.is_available())
        if cuda_avail:
            gpu_name = torch.cuda.get_device_name(0)
            vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
            backend = "cuda"
        else:
            backend = "cpu"

    return {
        "is_vercel_serverless": is_vercel,
        "training_allowed": (not is_vercel) and torch_avail,
        "cpu_cores": cpu_cores,
        "ram_total_gb": ram_total_gb,
        "ram_available_gb": ram_avail_gb,
        "disk_free_gb": disk_free_gb,
        "torch_available": torch_avail,
        "cuda_available": cuda_avail,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "training_backend": backend,
    }


def recommend_adaptive_hyperparams(model_profile: str, hw: Dict[str, Any]) -> Dict[str, Any]:
    """Compute realistic adaptive training config for Tiny-01 or BumbleCore-12M."""
    is_cuda = bool(hw.get("cuda_available"))
    vram = float(hw.get("vram_gb", 0.0))
    if model_profile == "gnnm-01-tiny":
        return {
            "batch_size": 16 if is_cuda and vram >= 8 else 4,
            "grad_accum_steps": 1 if is_cuda and vram >= 8 else 2,
            "seq_len": 256 if is_cuda else 128,
            "cpt_lr": 8e-4,
            "sft_lr": 3e-4,
            "warmup_ratio": 0.1,
            "weight_decay": 0.01,
            "grad_clip": 1.0,
            "precision": "bf16" if is_cuda else "fp32",
            "checkpoint_interval": 25,
            "validation_interval": 10,
            "num_workers": 2 if is_cuda else 0,
            "estimated_tokens_per_sec": 85000 if is_cuda else 6500,
        }
    # BumbleCore-12M
    return {
        "batch_size": 12 if is_cuda and vram >= 12 else 2,
        "grad_accum_steps": 2 if is_cuda and vram >= 12 else 4,
        "seq_len": 512 if is_cuda else 256,
        "cpt_lr": 5e-4,
        "sft_lr": 2e-4,
        "warmup_ratio": 0.1,
        "weight_decay": 0.02,
        "grad_clip": 1.0,
        "precision": "bf16" if is_cuda else "fp32",
        "checkpoint_interval": 25,
        "validation_interval": 10,
        "num_workers": 2 if is_cuda else 0,
        "estimated_tokens_per_sec": 32000 if is_cuda else 1200,
    }
