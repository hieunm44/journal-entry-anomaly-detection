"""BƯỚC 6 — Đánh giá bằng bất thường giả lập (synthetic)."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import RobustScaler

from config import MODELS, ML_FEATURES
from features import build_features, build_onehot_features
from models import fit_detectors


def inject_synthetic(w: pd.DataFrame, n_global=40, n_local=40, seed=42):
    """Tiêm 40 bút toán GLOBAL (đối tác mới + số tiền cực lớn) và 40 LOCAL
    (cặp DR-CR + đối tác phổ biến, nhưng tổ hợp 3 chiều chưa từng có)."""
    rng = np.random.RandomState(seed)

    existing_3way = set(
        w["dr_tk"].astype(str) + "|" + w["cr_tk"].astype(str) + "|" + w["partner_code"].astype(str)
    )
    common_pairs = w["dr_cr_pair"].value_counts().head(10).index.tolist()
    common_partner = w["partner_code"].dropna().value_counts().head(10).index.tolist()
    big_amount = w["abs_amount"].quantile(0.99) * 8
    rows, labels = [], []

    for i in range(n_global):
        base = w.sample(1, random_state=seed + i).iloc[0].to_dict()
        base["partner_code"] = f"SYN_G_{seed}_{i}"
        base["partner_name"] = "SYNTHETIC_GLOBAL"
        base["amount_vnd"] = big_amount * rng.uniform(0.8, 1.5)
        base["abs_amount"] = abs(base["amount_vnd"])
        rows.append(base); labels.append(1)

    created, attempts = 0, 0
    while created < n_local and attempts < n_local * 200:
        attempts += 1
        pair = rng.choice(common_pairs)
        partner = rng.choice(common_partner)
        dr_tk, cr_tk = pair.split("→")
        if f"{dr_tk}|{cr_tk}|{partner}" in existing_3way:
            continue
        median_amt = w.loc[w["dr_cr_pair"] == pair, "abs_amount"].median()
        if pd.isna(median_amt) or median_amt <= 0:
            continue
        base = w.sample(1, random_state=seed * 7 + created).iloc[0].to_dict()
        base["dr_tk"] = dr_tk; base["cr_tk"] = cr_tk
        base["dr_cr_pair"] = pair; base["partner_code"] = partner
        base["amount_vnd"] = median_amt * rng.uniform(0.85, 1.15)
        base["abs_amount"] = abs(base["amount_vnd"])
        rows.append(base); labels.append(1); created += 1

    n_real = len(w)
    augmented = pd.concat([w, pd.DataFrame(rows)], ignore_index=True)
    y_labels = np.concatenate([np.zeros(n_real), np.array(labels)])
    return augmented, y_labels, len(rows)


def evaluate_models(w, ohe_encoders_fit, rng, ae_epochs, seeds=(1, 2, 3, 4, 5)):
    """Mỗi seed: tiêm dữ liệu giả → train lại 4 mô hình → đo AUC và recall@5%.
    Trả {mô hình: (mean, std)} cho 4 mô hình + CONSENSUS + recall@5%."""
    results = {m: [] for m in MODELS + ["CONSENSUS", "recall@5%"]}

    for k_seed, sd in enumerate(seeds, 1):
        t0 = time.time()
        print(f"── Seed {sd} ({k_seed}/{len(seeds)}) ──")
        aug, y, n_inj = inject_synthetic(w, seed=sd)
        aug = build_features(aug)
        Xa_freq = RobustScaler().fit_transform(aug[ML_FEATURES].astype(float).values)
        # Dùng từ điển gốc (không fit lại) để cột OTHER hứng đối tác mới
        Xa_ohe, _ = build_onehot_features(aug, fit_encoders=ohe_encoders_fit)
        sc, _, _, _ = fit_detectors(Xa_freq, Xa_ohe, rng, ae_epochs)

        for m in MODELS:
            results[m].append(roc_auc_score(y, sc[m]))

        # Consensus có trọng số: trọng số tỷ lệ với (AUC − 0.5), giống BƯỚC 7
        seed_w_raw = {m: max(results[m][-1] - 0.5, 0) for m in MODELS}
        seed_w_tot = sum(seed_w_raw.values()) or 1.0
        rank_scores = sum((seed_w_raw[m] / seed_w_tot) * pd.Series(sc[m]).rank(pct=True).values for m in MODELS)
        results["CONSENSUS"].append(roc_auc_score(y, rank_scores))

        k = max(1, int(0.05 * len(rank_scores)))
        top_k = np.argsort(rank_scores)[::-1][:k]
        results["recall@5%"].append(y[top_k].sum() / n_inj)

        print("   AUC: " + "  ".join(f"{m}={results[m][-1]:.3f}" for m in MODELS + ["CONSENSUS"])
              + f" | recall@5%={results['recall@5%'][-1]:.3f}  ({time.time()-t0:.0f}s)")

    return {m: (np.mean(v), np.std(v)) for m, v in results.items()}


def results_table(eval_results) -> pd.DataFrame:
    rows = []
    for m, (mu, sd) in eval_results.items():
        q = "" if m == "recall@5%" else ("Tốt" if mu > 0.8 else ("Trung bình" if mu > 0.7 else "Yếu"))
        rows.append({"Mô hình": m, "Trung bình": round(mu, 3), "Std": round(sd, 3), "Đánh giá": q})
    return pd.DataFrame(rows).set_index("Mô hình")
