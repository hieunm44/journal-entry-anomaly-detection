"""BƯỚC 3 — Feature Engineering (mỗi bút toán → một dãy số)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, RobustScaler

from config import CAT_COLS_OHE, ML_FEATURES, NUM_COLS_OHE


def build_features(w: pd.DataFrame) -> pd.DataFrame:
    w = w.copy()
    w["log_abs_amount"] = np.log1p(w["abs_amount"])

    # z-score theo nhóm: số tiền lệch bao nhiêu độ lệch chuẩn so với các bút toán cùng nhóm
    def group_z(val_col, grp_col):
        g = w.groupby(grp_col)[val_col]
        mu = g.transform("mean")
        sigma = g.transform("std").replace(0, np.nan)
        return ((w[val_col] - mu) / sigma).abs().fillna(0).clip(0, 10)

    w["z_amt_dr"] = group_z("abs_amount", "dr_tk")
    w["z_amt_cr"] = group_z("abs_amount", "cr_tk")
    w["z_amt_dr_cr"] = group_z("abs_amount", "dr_cr_pair")

    # frequency encoding: thay mã bằng số lần xuất hiện
    for col, feat in [("dr_tk", "freq_dr"), ("cr_tk", "freq_cr"),
                      ("dr_cr_pair", "freq_dr_cr_pair"), ("partner_code", "freq_partner")]:
        w[feat] = w[col].map(w[col].value_counts()).fillna(1)

    dr_partner = w["dr_tk"].astype(str) + "|" + w["partner_code"].astype(str)
    w["freq_dr_partner"] = dr_partner.map(dr_partner.value_counts()).fillna(1)

    weekday = w["recorded_date"].dt.weekday.fillna(-1).astype(int)
    w["is_weekend"] = (weekday >= 5).astype(int)
    w["is_month_end"] = w["recorded_date"].dt.is_month_end.fillna(False).astype(int)
    w["month"] = w["recorded_date"].dt.month.fillna(0).astype(int)
    return w


def build_freq_matrix(w: pd.DataFrame) -> np.ndarray:
    """X_freq: 16 đặc trưng chuẩn hoá bằng RobustScaler (cho IF / LOF / KMeans)."""
    return RobustScaler().fit_transform(w[ML_FEATURES].astype(float).values)


def build_onehot_features(w: pd.DataFrame, fit_encoders: dict | None = None):
    """One-hot CAT_COLS_OHE (+ cột OTHER cho giá trị mới) + min-max NUM_COLS_OHE về [0,1].

    fit_encoders: từ điển từ lần chạy trước (để dữ liệu mới dùng lại đúng từ điển cũ).
    """
    encoders = fit_encoders if fit_encoders is not None else {}
    ohe_parts = []

    for col in CAT_COLS_OHE:
        if col not in encoders:
            encoders[col] = sorted(w[col].astype(str).unique())
        val_to_idx = {v: i for i, v in enumerate(encoders[col])}
        n_cats = len(encoders[col]) + 1  # +1 cho cột OTHER
        mat = np.zeros((len(w), n_cats), dtype=np.float32)
        for i, val in enumerate(w[col].astype(str)):
            mat[i, val_to_idx.get(val, len(encoders[col]))] = 1.0
        ohe_parts.append(mat)

    num_data = w[NUM_COLS_OHE].astype(float).values
    if "num_scaler" not in encoders:
        encoders["num_scaler"] = MinMaxScaler()
        num_scaled = encoders["num_scaler"].fit_transform(num_data)
    else:
        num_scaled = encoders["num_scaler"].transform(num_data)
    num_scaled = np.clip(num_scaled, 0.0, 1.0).astype(np.float32)

    return np.hstack(ohe_parts + [num_scaled]), encoders
