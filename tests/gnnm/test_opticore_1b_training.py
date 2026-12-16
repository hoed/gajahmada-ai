"""Tests for OptiCore-1B Windows 11 training runner, hardware check, and smoke recovery."""
from __future__ import annotations

import pytest

from gajahmada_ai.gnnm.model import HAS_TORCH


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required for OptiCore-1B training tests")
def test_opticore_1b_hardware_check_and_smoke_test():
    from scripts.train_opticore_1b_local import SOURCE_300M_REPO, TARGET_1B_REPO, inspect_hardware, run_smoke_test

    assert TARGET_1B_REPO != SOURCE_300M_REPO
    hw = inspect_hardware()
    assert "vram_gb" in hw and "feasible_mode" in hw
    assert run_smoke_test() == 0
