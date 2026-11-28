"""BƯỚC 1 — Nạp và làm sạch dữ liệu."""
from __future__ import annotations

import numpy as np  # noqa: F401  (giữ để đồng bộ với notebook)
import pandas as pd

# pandas 3 đổi cách .astype(str) xử lý ô trống (giữ NaN thay vì chữ "nan") → kết quả sẽ khác.
# Đưa pandas về cách xử lý của pandas 2 (bản code gốc được viết và chạy ra kết quả như vậy).
if int(pd.__version__.split(".")[0]) >= 3:
    pd.set_option("future.infer_string", False)

COLUMN_RENAME = {
    "Recorded date": "recorded_date",
    "Voucher date": "voucher_date",
    "Voucher number": "voucher_no",
    "Description": "description",
    "Dr": "dr_tk",
    "Cr": "cr_tk",
    "VND": "amount_vnd",
    "Code": "partner_code",
    "Customer/ Supplier name": "partner_name",
    "UPC Dr": "upc_dr",
    "UPC Account name Dr.": "upc_dr_name",
    "UPC Cr": "upc_cr",
    "UPC Account name Dr. .1": "upc_cr_name",
    "Currency": "currency",
    "Original": "amount_orig",
}


def load_upcm(path: str) -> pd.DataFrame:
    """Đọc file Excel sổ nhật ký, đổi tên cột và tạo các cột dẫn xuất cơ bản."""
    # Số tài khoản là MÃ, không phải số để cộng trừ → ép thành chữ
    df = pd.read_excel(path, dtype={"Dr": str, "Cr": str, "UPC Dr ": str, "UPC Cr ": str})
    df.columns = df.columns.str.strip()
    df = df.rename(columns=COLUMN_RENAME)

    df["recorded_date"] = pd.to_datetime(df["recorded_date"], errors="coerce")
    df["voucher_date"] = pd.to_datetime(df["voucher_date"], errors="coerce")

    df["is_negative"] = (df["amount_vnd"] < 0).astype(int)    # bút toán âm (đảo/điều chỉnh)
    df["abs_amount"] = df["amount_vnd"].abs()
    df["has_fx"] = df["currency"].notna().astype(int)         # có ghi ngoại tệ

    # Độ trễ hạch toán = ngày ghi sổ − ngày chứng từ (ép vào 0..365 ngày)
    df["posting_lag"] = (df["recorded_date"] - df["voucher_date"]).dt.days.fillna(0).clip(0, 365)

    # Cặp định khoản Nợ→Có và loại tài khoản (chữ số đầu)
    df["dr_cr_pair"] = df["dr_tk"].astype(str) + "→" + df["cr_tk"].astype(str)
    df["dr_class"] = df["dr_tk"].astype(str).str[0]
    df["cr_class"] = df["cr_tk"].astype(str).str[0]
    df["dr_cr_class_pair"] = df["dr_class"] + "→" + df["cr_class"]

    # Số dòng hạch toán trong cùng một chứng từ
    df["voucher_line_count"] = df["voucher_no"].map(df["voucher_no"].value_counts())
    return df


def summarize(df: pd.DataFrame) -> None:
    print("✓ TÓM TẮT DỮ LIỆU SAU BƯỚC 1")
    print(f"  Tổng số bút toán  : {len(df):,}")
    print(f"  TK Nợ duy nhất    : {df['dr_tk'].nunique()}")
    print(f"  TK Có duy nhất    : {df['cr_tk'].nunique()}")
    print(f"  Cặp DR-CR duy nhất: {df['dr_cr_pair'].nunique()}")
    print(f"  Đối tác duy nhất  : {df['partner_code'].nunique()}")
    print(f"  Bút toán âm       : {df['is_negative'].sum()}")
    print(f"  Có ngoại tệ       : {df['has_fx'].sum()}")
    print(f"  Trễ hạch toán max : {df['posting_lag'].max():.0f} ngày")
    print(f"  Số dòng/chứng từ  : max={df['voucher_line_count'].max()}")
