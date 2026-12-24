"""CNC Milling Predictive Maintenance under Distribution Shift."""

from __future__ import annotations

import os
import random
import numpy as np

SEED: int = 42

RAW_NUMERIC_COLS: list[str] = [
    "nhiet_do_moi_truong",
    "nhiet_do_quy_trinh",
    "toc_do_quay",
    "momen_xoan",
    "do_mon_dao",
]

RAW_CATEGORICAL_COLS: list[str] = [
    "loai_san_pham",
    "ca_lam_viec",
]

TARGET_COL: str = "hong_hoc"
PRODUCT_ORDER: list[str] = ["L", "M", "H"]
SHIFT_ORDER: list[str] = ["Sáng", "Chiều", "Đêm"]


def set_global_seed(seed: int = SEED) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for deterministic runs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def main() -> None:
    from mle.run_pipeline import cli_main

    cli_main()
