import numpy as np
import pandas as pd
import pytest

from config import CAT_COLS_OHE, ML_FEATURES, NUM_COLS_OHE
from eda import benford_test
from evaluation import inject_synthetic
from features import build_features, build_freq_matrix, build_onehot_features
from scoring import classify, compute_ap


@pytest.fixture(scope="module")
def df():
    rng = np.random.RandomState(0)
    n = 400
    d = pd.DataFrame({
        "recorded_date": pd.date_range("2022-07-01", periods=n, freq="8h"),
        "voucher_no": [f"V{i//2}" for i in range(n)],
        "dr_tk": rng.choice(["111", "131", "331", "642"], n),
        "cr_tk": rng.choice(["511", "112", "338"], n),
        "partner_code": rng.choice([f"P{i}" for i in range(15)], n),
        "partner_name": "x",
        "amount_vnd": rng.lognormal(12, 1.5, n),
        "currency": [None] * n,
    })
    d["voucher_date"] = d["recorded_date"] - pd.to_timedelta(rng.randint(0, 5, n), unit="D")
    d["abs_amount"] = d["amount_vnd"].abs()
    d["is_negative"] = 0
    d["has_fx"] = 0
    d["posting_lag"] = (d["recorded_date"] - d["voucher_date"]).dt.days.clip(0, 365)
    d["dr_cr_pair"] = d["dr_tk"] + "→" + d["cr_tk"]
    d["voucher_line_count"] = d["voucher_no"].map(d["voucher_no"].value_counts())
    return d


def test_features_shape_and_range(df):
    w = build_features(df)
    X = build_freq_matrix(w)
    assert X.shape == (len(df), len(ML_FEATURES))
    Xo, enc = build_onehot_features(w)
    assert Xo.min() >= 0 and Xo.max() <= 1
    n_ohe = sum(len(enc[c]) + 1 for c in CAT_COLS_OHE)
    assert Xo.shape[1] == n_ohe + len(NUM_COLS_OHE)
    assert np.all(Xo[:, :n_ohe].sum(axis=1) == len(CAT_COLS_OHE))


def test_onehot_unseen_goes_to_other(df):
    w = build_features(df)
    _, enc = build_onehot_features(w)
    w2 = w.copy()
    w2["partner_code"] = "NEW"
    Xo, _ = build_onehot_features(w2, fit_encoders=enc)
    start = sum(len(enc[c]) + 1 for c in CAT_COLS_OHE[:2])
    other_col = start + len(enc["partner_code"])
    assert Xo[:, other_col].all()


def test_inject_synthetic(df):
    w = build_features(df)
    aug, y, n = inject_synthetic(w, n_global=5, n_local=5, seed=1)
    assert len(aug) == len(w) + n and y.sum() == n and n == 10


def test_ap_in_unit_interval_and_classify(df):
    ap = compute_ap(build_features(df))
    assert ap.min() >= 0 and ap.max() <= 1
    assert classify(0.9, 0.1, 0.5, 0.5) == "GLOBAL"
    assert classify(0.1, 0.9, 0.5, 0.5) == "LOCAL"
    assert classify(0.1, 0.1, 0.5, 0.5) == "normal"


def test_benford_returns_valid_pvalue(df):
    obs, exp, chi2, p = benford_test(df["abs_amount"])
    assert abs(obs.sum() - 1) < 1e-9 and 0 <= p <= 1
