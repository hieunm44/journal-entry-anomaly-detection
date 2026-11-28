"""BƯỚC 2 — Phân tích khám phá (EDA) + Benford's Law."""
from __future__ import annotations

import os

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")  # chạy không cần màn hình; hình được lưu ra file
import matplotlib.pyplot as plt  # noqa: E402


def benford_test(amounts: pd.Series):
    """Tần suất chữ số đầu tiên có theo log10(1 + 1/d) không?"""
    pos = amounts[amounts > 0]
    first_digits = pd.to_numeric(
        pos.astype(np.int64).astype(str).str[0], errors="coerce"
    ).dropna().astype(int)
    first_digits = first_digits[first_digits.between(1, 9)]
    expected_p = {d: np.log10(1 + 1 / d) for d in range(1, 10)}
    observed = first_digits.value_counts().sort_index().reindex(range(1, 10), fill_value=0)
    expected = pd.Series(expected_p) * len(first_digits)
    chi2, pval = stats.chisquare(observed, expected)
    return observed / len(first_digits), pd.Series(expected_p), chi2, pval


def run_eda(df: pd.DataFrame, fig_dir: str | None) -> dict:
    """Vẽ và lưu các biểu đồ EDA. fig_dir=None → không vẽ, chỉ tính Benford."""
    obs_p, exp_p, chi2_val, pval = benford_test(df["abs_amount"])
    print(f"✓ Benford: chi² = {chi2_val:.1f} | p = {pval:.4f} → "
          + ("LỆCH có ý nghĩa (p<0.05)" if pval < 0.05 else "Phù hợp Benford"))
    if fig_dir is None:
        return {"chi2": chi2_val, "pval": pval}
    os.makedirs(fig_dir, exist_ok=True)

    pos = df["abs_amount"][df["abs_amount"] > 0]
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.hist(np.log1p(pos), bins=50, color="#4C78A8", edgecolor="white", lw=0.3)
    ax.set_title("Phân phối log(|VND|)"); ax.set_xlabel("log(1 + |VND|)")
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "2_1_amount_dist.png"), dpi=120); plt.close(fig)

    top_pairs = df["dr_cr_pair"].value_counts().head(15)
    fig, ax = plt.subplots(figsize=(7, 4))
    top_pairs.plot(kind="barh", ax=ax, color="#72B7B2")
    ax.set_title("Top 15 cặp DR→CR phổ biến nhất"); ax.set_xlabel("Số bút toán"); ax.invert_yaxis()
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "2_2_top_pairs.png"), dpi=120); plt.close(fig)
    print(f"✓ 15 cặp DR→CR đầu chiếm {top_pairs.sum()/len(df)*100:.1f}% tổng số bút toán")

    lag_nonzero = df["posting_lag"][df["posting_lag"] > 0]
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.hist(lag_nonzero, bins=30, color="#E45756", edgecolor="white", lw=0.3)
    ax.set_title(f"Độ trễ hạch toán (n={len(lag_nonzero)})"); ax.set_xlabel("Số ngày trễ")
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "2_3_posting_lag.png"), dpi=120); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(range(1, 10), obs_p.values, color="#4C78A8", alpha=0.8, label="Quan sát")
    ax.plot(range(1, 10), exp_p.values, "o-", color="#E45756", lw=2, label="Benford kỳ vọng")
    ax.set_title(f"Benford's Law — chi²={chi2_val:.1f}, p={pval:.4f}")
    ax.set_xlabel("Chữ số đầu tiên"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "2_5_benford.png"), dpi=120); plt.close(fig)
    return {"chi2": chi2_val, "pval": pval}
