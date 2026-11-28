"""BƯỚC 5 — Tính AP, RE, AS và phân loại GLOBAL / LOCAL."""
from __future__ import annotations

import os

import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

AP_COLS = ["dr_tk", "cr_tk", "partner_code", "dr_cr_pair"]


def _minmax(x):
    return (x - x.min()) / (x.max() - x.min() + 1e-9)


def compute_ap(work: pd.DataFrame) -> np.ndarray:
    """AP = 0.8 × AP_categorical + 0.2 × AP_amount (độ hiếm thuộc tính), chuẩn hoá [0,1]."""
    n = len(work)
    log_p_sum = np.zeros(n)
    for col in AP_COLS:
        n_j = work[col].map(work[col].value_counts()).fillna(1).values
        log_p_sum += -np.log(n_j / n + 1e-9)
    ap_cat = _minmax(log_p_sum)
    ap_amt = _minmax(work["z_amt_dr_cr"].values.copy())
    return _minmax(0.8 * ap_cat + 0.2 * ap_amt)


def compute_re(ae_scores: np.ndarray) -> np.ndarray:
    return _minmax(ae_scores)


def classify(ap_val, re_val, ap_thresh, re_thresh):
    ap_hi = ap_val >= ap_thresh
    re_hi = re_val >= re_thresh
    if ap_hi and re_hi:
        return "GLOBAL" if ap_val >= re_val else "LOCAL"
    elif ap_hi:
        return "GLOBAL"
    elif re_hi:
        return "LOCAL"
    return "normal"


def add_scores(work: pd.DataFrame, ae_scores: np.ndarray, alpha: float):
    """Thêm cột AP, RE, AS, anomaly_type vào work. Trả (AP, RE, ngưỡng AP, ngưỡng RE)."""
    ap, re = compute_ap(work), compute_re(ae_scores)
    work["AP"], work["RE"], work["AS"] = ap, re, alpha * re + (1 - alpha) * ap
    ap_t, re_t = np.percentile(ap, 75), np.percentile(re, 75)
    work["anomaly_type"] = [classify(a, r, ap_t, re_t) for a, r in zip(ap, re)]
    n = len(work)
    print(f"Ngưỡng: AP ≥ {ap_t:.3f} | RE ≥ {re_t:.3f}")
    for t, cnt in work["anomaly_type"].value_counts().items():
        print(f"  {t:8s}: {cnt:5,} ({cnt/n*100:.1f}%)")
    return ap, re, ap_t, re_t


def alpha_sweep(ap, re, ap_t, re_t, alpha_default,
                alphas=(0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0)) -> pd.DataFrame:
    """Với mỗi α, top 5% theo AS gồm bao nhiêu % GLOBAL / LOCAL / normal."""
    n = len(ap)
    topq_n = max(1, int(0.05 * n))
    rows = []
    for a in alphas:
        as_a = a * re + (1 - a) * ap
        top_i = np.argsort(as_a)[::-1][:topq_n]
        types = np.array([classify(ap[i], re[i], ap_t, re_t) for i in top_i])
        rows.append({"alpha": a,
                     "%GLOBAL": (types == "GLOBAL").mean() * 100,
                     "%LOCAL": (types == "LOCAL").mean() * 100,
                     "%normal": (types == "normal").mean() * 100})
    out = pd.DataFrame(rows)
    print(f"Alpha sweep — top 5% ({topq_n} bút toán):")
    print(out.round(1).to_string(index=False))
    return out


def plot_training_curve(losses, fig_dir):
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(range(1, len(losses) + 1), losses, color="#4C78A8", lw=2)
    ax.set_xlabel("Epoch"); ax.set_ylabel("BCE Loss")
    ax.set_title(f"AE Training Curve ({len(losses)} epochs)")
    ax.set_xlim([1, len(losses)])
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "4_9_ae_training_curve.png"), dpi=120); plt.close(fig)


def plot_latent_and_re(work, X_onehot, encoder_net, ae_scores, fig_dir):
    """5.6 không gian ẩn 3D và 5.7 sai số khôi phục từng bút toán."""
    encoder_net.eval()
    with torch.no_grad():
        latent = encoder_net(torch.FloatTensor(X_onehot)).numpy()
    atype = work["anomaly_type"].values
    idx_norm, idx_glob, idx_loc = atype == "normal", atype == "GLOBAL", atype == "LOCAL"

    fig = plt.figure(figsize=(10, 7))
    ax3 = fig.add_subplot(111, projection="3d")
    ax3.view_init(elev=25, azim=45)
    ax3.scatter(*latent[idx_norm].T, c="#4C78A8", alpha=0.2, s=6, label="Normal")
    ax3.scatter(*latent[idx_glob].T, c="#E45756", alpha=0.9, s=50, marker="^", label="GLOBAL")
    ax3.scatter(*latent[idx_loc].T, c="#F58518", alpha=0.9, s=50, marker="^", label="LOCAL")
    ax3.set_xlabel("z₁"); ax3.set_ylabel("z₂"); ax3.set_zlabel("z₃")
    ax3.set_title("Latent Space 3D (AE)"); ax3.legend()
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "5_6_latent_3d.png"), dpi=120); plt.close(fig)

    idx_all = np.arange(len(work))
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.scatter(idx_all[idx_norm], ae_scores[idx_norm], c="#4C78A8", alpha=0.3, s=5, label="Normal")
    ax.scatter(idx_all[idx_glob], ae_scores[idx_glob], c="#E45756", s=40, marker="^", label="GLOBAL")
    ax.scatter(idx_all[idx_loc], ae_scores[idx_loc], c="#F58518", s=40, marker="^", label="LOCAL")
    ax.set_xlabel("Transaction index"); ax.set_ylabel("BCE RE")
    ax.set_title("Reconstruction Error per Transaction (AE)"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "5_7_reconstruction_error.png"), dpi=120); plt.close(fig)
