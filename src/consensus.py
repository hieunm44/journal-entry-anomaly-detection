"""BƯỚC 7 — Consensus có trọng số (Bakumenko & Elragal, 2022)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import MODELS


def model_weights(eval_results) -> dict:
    """Trọng số mỗi mô hình ∝ (AUC − 0.5)."""
    raw = {m: max(eval_results[m][0] - 0.5, 0) for m in MODELS}
    total = sum(raw.values()) or 1.0
    return {m: v / total for m, v in raw.items()}


def equal_weights() -> dict:
    return {m: 1.0 / len(MODELS) for m in MODELS}


def add_consensus(work: pd.DataFrame, scores: dict, weights: dict, topq: float) -> None:
    """Mỗi mô hình bỏ phiếu cho top `topq` của nó; thêm rank_*, flag_*, consensus_score, votes."""
    for m in MODELS:
        work[f"rank_{m}"] = pd.Series(scores[m]).rank(pct=True).values
        work[f"flag_{m}"] = (scores[m] >= np.quantile(scores[m], 1 - topq)).astype(int)
    work["consensus_score"] = sum(weights[m] * work[f"rank_{m}"] for m in MODELS)
    work["votes"] = work[[f"flag_{m}" for m in MODELS]].sum(axis=1)
