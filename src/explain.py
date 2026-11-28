"""BƯỚC 8 — Giải thích bằng SHAP (có fallback "proxy" nếu không có SHAP)."""
from __future__ import annotations

import os
import time

import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from config import CAT_COLS_OHE, FEATURE_LABELS, NUM_COLS_OHE
from sampling import split_layers

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

try:
    import shap
    HAS_SHAP = True
except ImportError:  # pragma: no cover
    shap = None
    HAS_SHAP = False


def onehot_feature_names(ohe_encoders) -> list:
    """Cột thứ i của X_onehot thuộc thuộc tính gốc nào."""
    names = []
    for col in CAT_COLS_OHE:
        names.extend([col] * (len(ohe_encoders[col]) + 1))  # + cột OTHER
    names.extend(NUM_COLS_OHE)
    return names


def estimate_review_size(work: pd.DataFrame, n_mus: int) -> int:
    """Tính trước số bút toán sẽ vào mẫu kiểm toán (logic giống BƯỚC 9) → chỉ chạy SHAP cho chừng đó dòng."""
    sel = work.sort_values(["votes", "consensus_score"], ascending=[False, False]).reset_index(drop=True)
    l1, l2, rem = split_layers(sel)
    return len(pd.concat([l1, l2, rem.head(min(n_mus, len(rem)))]).drop_duplicates())


def compute_shap(work, X_onehot, encoder_net, decoder_net, n_review, nsamples):
    """Trả (shap_values, top_positions) cho n_review bút toán có consensus cao nhất."""
    top_positions = work["consensus_score"].nlargest(n_review).index.tolist()
    top_iloc = [work.index.get_loc(i) for i in top_positions]
    X_top = X_onehot[top_iloc]

    def ae_score(X_input):
        t = torch.FloatTensor(X_input.astype(np.float32))
        encoder_net.eval()
        with torch.no_grad():
            recon = decoder_net(encoder_net(t))
        return nn.BCEWithLogitsLoss(reduction="none")(recon, t).mean(dim=1).numpy()

    print("Chuẩn bị background SHAP (kmeans 50 điểm từ X_onehot)...")
    explainer = shap.KernelExplainer(ae_score, shap.kmeans(X_onehot, 50))
    print(f"Tính SHAP values cho top {n_review} bút toán...")
    t0 = time.time()
    shap_values = explainer.shap_values(X_top, nsamples=nsamples, l1_reg="num_features(5)")
    print(f"✓ SHAP xong ({(time.time()-t0)/60:.1f} phút) — shap_values {np.shape(shap_values)}")
    return shap_values, top_positions


def _feat_groups(names):
    groups = {}
    for i, f in enumerate(names):
        groups.setdefault(f, []).append(i)
    return groups


def plot_shap_importance(shap_values, names, n_review, fig_dir):
    groups = _feat_groups(names)
    imp = {f: np.abs(shap_values[:, idx]).sum(axis=1).mean() for f, idx in groups.items()}
    order = sorted(imp, key=imp.get, reverse=True)
    labels = [FEATURE_LABELS.get(f, f) for f in order]
    vals = [imp[f] for f in order]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(labels, vals, color=["#E45756" if v > np.mean(vals) else "#4C78A8" for v in vals])
    ax.set_xlabel("mean(|SHAP|) — tổng nhóm one-hot")
    ax.set_title(f"SHAP Feature Importance (AE) — top {n_review} bút toán nghi vấn")
    ax.invert_yaxis()
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "8_5_shap_importance.png"), dpi=120); plt.close(fig)


def _proxy_with_shap(work, pos):
    row = work.iloc[pos]
    cands = [(FEATURE_LABELS["posting_lag"], row["posting_lag"]),
             (FEATURE_LABELS["z_amt_dr_cr"], row["z_amt_dr_cr"]),
             (FEATURE_LABELS["log_abs_amount"], row["log_abs_amount"])]
    cands.sort(key=lambda x: x[1], reverse=True)
    return " | ".join(c[0] for c in cands[:3])


def _proxy_no_shap(work, pos):
    row = work.iloc[pos]
    top3 = sorted(
        [(FEATURE_LABELS.get(f, f), abs(row.get(f, 0)))
         for f in ["posting_lag", "z_amt_dr_cr", "log_abs_amount", "freq_partner"]],
        key=lambda x: x[1], reverse=True)[:3]
    return " | ".join(t[0] for t in top3)


def assign_reasons(work, shap_values=None, top_positions=None, names=None) -> None:
    """Gán cột `reason`: top 3 thuộc tính theo SHAP; dòng ngoài top (hoặc không có SHAP) dùng proxy."""
    if shap_values is None:
        work["reason"] = [_proxy_no_shap(work, work.index.get_loc(i)) for i in work.index]
        print("✓ Đã gán lý do proxy (không có SHAP).")
        return

    groups = _feat_groups(names)
    reasons = {}
    for rank_i, orig_idx in enumerate(top_positions):
        sv = shap_values[rank_i]
        grp_vals = {f: np.abs(sv[idx]).sum() for f, idx in groups.items()}
        top3 = sorted(grp_vals, key=grp_vals.get, reverse=True)[:3]
        reasons[orig_idx] = " | ".join(
            f"{'↑' if sv[groups[f][0]] > 0 else '↓'}{FEATURE_LABELS.get(f, f)}" for f in top3)
    work["reason"] = [reasons.get(idx, _proxy_with_shap(work, work.index.get_loc(idx))) for idx in work.index]
    print("✓ SHAP hoàn tất.")
