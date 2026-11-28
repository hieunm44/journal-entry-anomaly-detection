"""BƯỚC 9 (9.1–9.6) — Chọn mẫu kiểm toán 3 lớp (ISA 240 / ISA 530)."""
from __future__ import annotations

import pandas as pd

OUTPUT_COLS = [
    "recorded_date", "voucher_date", "voucher_no",
    "dr_tk", "cr_tk", "dr_cr_pair",
    "amount_vnd", "partner_code", "partner_name",
    "description", "has_fx", "is_negative", "posting_lag",
    "votes", "consensus_score", "AP", "RE", "AS", "anomaly_type", "reason",
]


def materiality_threshold(df: pd.DataFrame) -> float:
    a = df["amount_vnd"].abs()
    return a.mean() + 2 * a.std()


def split_layers(sorted_df: pd.DataFrame):
    """Trả (L1, L2, phần còn lại) từ bảng đã sắp xếp theo (votes, consensus) và reset_index."""
    l1 = sorted_df[sorted_df["votes"] >= 3]
    mat = materiality_threshold(sorted_df)
    l2 = sorted_df[(~sorted_df.index.isin(set(l1.index))) & (sorted_df["amount_vnd"].abs() >= mat)]
    rem = sorted_df[~sorted_df.index.isin(set(l1.index) | set(l2.index))]
    return l1, l2, rem


def select_audit_sample(work: pd.DataFrame, rng: int, n_mus: int = 30) -> dict:
    """L1: toàn bộ bút toán ≥ 3/4 phiếu. L2: số tiền ≥ mean+2·std. L3: MUS (xác suất ∝ |VND|)."""
    output = work.sort_values(["votes", "consensus_score"], ascending=[False, False]).reset_index(drop=True)

    layer1 = output[output["votes"] >= 3].copy()
    layer1["sample_layer"] = "L1_High_Risk"
    print(f"✓ Lớp 1 (≥3/4 phiếu): {len(layer1)} bút toán")

    materiality = materiality_threshold(output)
    already_l1 = set(layer1.index)
    layer2 = output[(~output.index.isin(already_l1)) & (output["amount_vnd"].abs() >= materiality)].copy()
    layer2["sample_layer"] = "L2_Material"
    print(f"✓ Ngưỡng trọng yếu (mean+2std): {materiality:,.0f} VND | Lớp 2: {len(layer2)} bút toán")

    remaining = output[~output.index.isin(already_l1 | set(layer2.index))].copy()
    n = min(n_mus, len(remaining))
    if n > 0 and remaining["amount_vnd"].abs().sum() > 0:
        prob = remaining["amount_vnd"].abs() / remaining["amount_vnd"].abs().sum()
        layer3 = remaining.sample(n=n, weights=prob, random_state=rng)
    else:
        layer3 = remaining.head(n)
    layer3 = layer3.copy()
    layer3["sample_layer"] = "L3_MUS"
    print(f"✓ Lớp 3 (MUS): {len(layer3)} bút toán, chọn từ {len(remaining):,} bút toán còn lại")

    review = pd.concat([layer1, layer2, layer3]).drop_duplicates()
    review = review.sort_values(["votes", "consensus_score"], ascending=[False, False]).reset_index(drop=True)

    print(f"\nTổng bút toán phân tích: {len(work):,} | TỔNG MẪU: {len(review)} "
          f"(GLOBAL={(review['anomaly_type']=='GLOBAL').sum()}, LOCAL={(review['anomaly_type']=='LOCAL').sum()})")
    return {"output": output, "layer1": layer1, "layer2": layer2, "layer3": layer3,
            "review_list": review, "materiality": materiality}


def print_top(review_list: pd.DataFrame, n: int = 10) -> None:
    print("=" * 70); print(f"TOP {n} BÚT TOÁN NGHI VẤN CAO NHẤT"); print("=" * 70)
    for i, row in review_list.head(n).iterrows():
        print(f"\n#{i+1:02d} [{row['sample_layer']}] | {str(row['voucher_no']):10s} | "
              f"DR {row['dr_tk']} → CR {row['cr_tk']}")
        print(f"    Số tiền  : {row['amount_vnd']:>18,.0f} VND{'  [ÂM!]' if row['is_negative'] else ''}")
        print(f"    Đối tác  : {str(row['partner_code'])[:8]} {str(row['partner_name'])[:25]}")
        print(f"    Trễ hạch : {int(row['posting_lag'])} ngày | Ngoại tệ: {'Có' if row['has_fx'] else 'Không'}")
        print(f"    Phân loại: {row['anomaly_type']:6s} | Phiếu: {int(row['votes'])}/4 | AS={row['AS']:.3f}")
        print(f"    Lý do    : {str(row['reason'])[:80]}")
