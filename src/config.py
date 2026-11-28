"""Cấu hình trung tâm: mọi tham số chính nằm ở đây (tương ứng ô 0.2 của notebook)."""
from __future__ import annotations

from dataclasses import dataclass

# Thuộc tính phân loại → one-hot cho Autoencoder
CAT_COLS_OHE = ["dr_tk", "cr_tk", "partner_code"]

# Thuộc tính số → đưa vào Autoencoder cùng one-hot
NUM_COLS_OHE = [
    "log_abs_amount", "is_negative",
    "z_amt_dr", "z_amt_cr", "z_amt_dr_cr",
    "posting_lag", "is_weekend", "is_month_end", "month",
    "has_fx", "voucher_line_count",
]

# 16 đặc trưng cho Isolation Forest / LOF / KMeans (X_freq)
ML_FEATURES = [
    "log_abs_amount", "is_negative",
    "z_amt_dr", "z_amt_cr", "z_amt_dr_cr",
    "freq_dr", "freq_cr", "freq_dr_cr_pair", "freq_partner", "freq_dr_partner",
    "posting_lag", "is_weekend", "is_month_end", "month",
    "has_fx", "voucher_line_count",
]

MODELS = ["IF", "LOF", "KMeans", "AE"]

# Nhãn tiếng Việt cho lý do SHAP
FEATURE_LABELS = {
    "dr_tk": "TK Nợ hiếm gặp",
    "cr_tk": "TK Có hiếm gặp",
    "partner_code": "Đối tác hiếm gặp",
    "log_abs_amount": "Số tiền bất thường",
    "is_negative": "Bút toán đảo chiều (âm)",
    "z_amt_dr": "Lệch chuẩn vs TK Nợ",
    "z_amt_cr": "Lệch chuẩn vs TK Có",
    "z_amt_dr_cr": "Lệch chuẩn trong cặp DR-CR",
    "posting_lag": "Trễ hạch toán nhiều ngày",
    "is_weekend": "Ghi sổ cuối tuần",
    "is_month_end": "Ghi sổ cuối tháng",
    "month": "Thời điểm bất thường",
    "has_fx": "Có giao dịch ngoại tệ",
    "voucher_line_count": "Chứng từ nhiều dòng",
}


@dataclass
class Config:
    """Tham số chạy pipeline. Giá trị mặc định = giá trị trong notebook gốc."""

    data_path: str = "data/upcm_org.xlsx"
    out_dir: str = "outputs"
    rng: int = 42            # hạt giống ngẫu nhiên
    topq: float = 0.05       # mỗi mô hình gắn cờ top 5%
    alpha: float = 0.5       # trọng số trộn RE và AP
    ae_epochs: int = 175     # số epoch huấn luyện Autoencoder
    eval_seeds: tuple = (1, 2, 3, 4, 5)   # seed tiêm bất thường ở bước đánh giá
    shap_nsamples: int = 300
    n_mus: int = 30          # số bút toán tối đa của lớp 3 (MUS)
    run_eval: bool = True    # BƯỚC 6 (chậm)
    run_shap: bool = True    # BƯỚC 8 (chậm); tắt → dùng lý do "proxy"
    save_figures: bool = True
    out_xlsx: str = "v3_1_anomaly_report.xlsx"
