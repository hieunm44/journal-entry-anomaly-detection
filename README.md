# Journal Entry Anomaly Detection

Phát hiện **bút toán bất thường** trong sổ nhật ký kế toán (UPCM) và chọn **mẫu kiểm toán** để kiểm toán viên xem xét.
Kết hợp bốn mô hình (Isolation Forest, LOF, KMeans, Autoencoder), chấm điểm theo độ hiếm thuộc tính và sai số khôi phục,
bỏ phiếu có trọng số, giải thích bằng SHAP và xuất báo cáo Excel.

Dữ liệu mẫu: `upcm_org.xlsx` — 4.218 bút toán, 07–11/2022.

**Tài liệu tham khảo:** Schreyer et al. (2017, arXiv:1709.05254); Schreyer & Sattarov (GTC 2018);
Bakumenko & Elragal (2022).

---

## 1. Phương pháp

```
Excel ─► 1. Nạp & làm sạch ─► 2. EDA + Benford
      ─► 3. Đặc trưng: X_freq (16 cột, RobustScaler) + X_onehot (~239 cột, trong [0,1])
      ─► 4. Bốn mô hình:  Isolation Forest, LOF, KMeans (trên X_freq)   ─┐
                          Autoencoder PyTorch (trên X_onehot)            ─┤ điểm bất thường
      ─► 5. AP (độ hiếm thuộc tính), RE (sai số khôi phục), AS = α·RE + (1−α)·AP
            → phân loại GLOBAL / LOCAL / normal
      ─► 6. Đánh giá bằng bất thường giả lập (5 seed): AUC, recall@5%
      ─► 7. Consensus: trọng số mô hình ∝ (AUC − 0.5), mỗi mô hình bỏ phiếu top 5%
      ─► 8. SHAP: lý do cho từng bút toán (top 3 thuộc tính)
      ─► 9. Mẫu kiểm toán 3 lớp (ISA 240 / ISA 530) ─► Excel tô màu
```

- **GLOBAL**: bút toán có thuộc tính hiếm (tài khoản, đối tác, cặp Nợ→Có). **LOCAL**: từng thành phần phổ biến
  nhưng tổ hợp lạ, Autoencoder khôi phục kém.
- **Mẫu kiểm toán**: **L1** toàn bộ bút toán được ≥ 3/4 mô hình gắn cờ; **L2** số tiền ≥ mean + 2·std;
  **L3** MUS — chọn ngẫu nhiên với xác suất ∝ |VND|, tối đa 30 dòng.

## 2. Cấu trúc thư mục

```
journal-entry-anomaly-detection/
├── README.md
├── requirements.txt          # phiên bản tối thiểu
├── requirements-lock.txt     # phiên bản chính xác đã kiểm chứng
├── pytest.ini
├── data/                     # đặt upcm_org.xlsx ở đây (không commit, xem mục 4)
├── src/
│   ├── main.py               # điểm vào dòng lệnh
│   ├── pipeline.py           # ghép các bước
│   ├── config.py             # tham số và danh sách cột
│   ├── data.py               # 1. nạp & làm sạch
│   ├── eda.py                # 2. EDA, Benford
│   ├── features.py           # 3. đặc trưng
│   ├── models.py             # 4. IF, LOF, KMeans, Autoencoder
│   ├── scoring.py            # 5. AP, RE, AS, GLOBAL/LOCAL
│   ├── evaluation.py         # 6. tiêm bất thường giả lập, AUC
│   ├── consensus.py          # 7. trọng số và bỏ phiếu
│   ├── explain.py            # 8. SHAP
│   ├── sampling.py           # 9. chọn mẫu kiểm toán
│   └── report.py             # 9. xuất Excel
├── tests/                    # kiểm thử đơn vị
└── outputs/                  # kết quả chạy (không commit)
```

## 3. Cài đặt

Yêu cầu: Python ≥ 3.10 (đã chạy ở 3.13.11, Linux). Không cần GPU — Autoencoder nhỏ, chạy CPU.

```bash
git clone https://github.com/hieunm44/journal-entry-anomaly-detection.git
cd journal-entry-anomaly-detection
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate

# Cách A — đúng phiên bản đã kiểm chứng (khuyến nghị để tái lập số liệu)
pip install -r requirements-lock.txt

# Cách B — phiên bản mới hơn
pip install -r requirements.txt
```

> **pandas 3.x** đổi cách `.astype(str)` xử lý ô trống. Code tự bật `future.infer_string=False` để giữ hành vi
> của pandas 2 (xem `src/data.py`); phiên bản đã kiểm chứng là pandas 2.3.3.
>
> **SHAP** là tuỳ chọn. Nếu không cài, pipeline vẫn chạy và dùng lý do "proxy" (độ trễ, z-score, số tiền)
> thay cho SHAP.

## 4. Dữ liệu

File đầu vào: `data/upcm_org.xlsx` — 4.218 dòng × 15 cột. File **không nằm trong git** (dữ liệu kế toán thật);
đặt vào `data/` hoặc truyền `--data`.

| Cột gốc | Ý nghĩa | Tên sau khi nạp |
|---|---|---|
| Recorded date / Voucher date | ngày ghi sổ / ngày chứng từ | `recorded_date` / `voucher_date` |
| Voucher number | số chứng từ | `voucher_no` |
| Description | diễn giải | `description` |
| Dr / Cr | TK Nợ / TK Có (đọc dạng **chữ**, vì là mã) | `dr_tk` / `cr_tk` |
| VND | số tiền | `amount_vnd` |
| Code / Customer/ Supplier name | mã & tên đối tác | `partner_code` / `partner_name` |
| UPC Dr, UPC Account name Dr., UPC Cr, UPC Account name Dr. .1 | tài khoản UPC | `upc_*` |
| Currency / Original | ngoại tệ / nguyên tệ | `currency` / `amount_orig` |

Tên cột thừa dấu cách (vd `UPC Dr `) được `strip()` tự động.

## 5. Chạy

```bash
# Đầy đủ (mặc định: 175 epoch, đánh giá 5 seed, SHAP)
python src/main.py --data data/upcm_org.xlsx --out outputs

# Chạy nhanh để thử
python src/main.py --epochs 20 --skip-eval --skip-shap
```

| Tuỳ chọn | Mặc định | Ý nghĩa |
|---|---|---|
| `--data` | `data/upcm_org.xlsx` | file Excel đầu vào |
| `--out` | `outputs` | thư mục kết quả |
| `--seed` | 42 | hạt giống ngẫu nhiên |
| `--epochs` | 175 | số epoch Autoencoder |
| `--topq` | 0.05 | mỗi mô hình gắn cờ top 5% |
| `--alpha` | 0.5 | trọng số RE trong AS = α·RE + (1−α)·AP |
| `--skip-eval` | — | bỏ bước 6 → consensus dùng trọng số đều (0.25/mô hình) |
| `--skip-shap` | — | bỏ bước 8 → lý do "proxy" |
| `--no-figures` | — | không lưu biểu đồ |

Gọi từ code:

```python
import sys; sys.path.insert(0, "src")
from config import Config
from pipeline import run

result = run(Config(data_path="data/upcm_org.xlsx", ae_epochs=175))
result["review_list"]   # DataFrame mẫu kiểm toán
```

Thời gian tham khảo trên CPU: toàn bộ ≈ 6 phút khi bỏ SHAP (Autoencoder vài phút, bước 6 khoảng 4–5 phút);
SHAP thêm vài phút.

### Kết quả đầu ra

| File | Nội dung |
|---|---|
| `outputs/anomaly_report.xlsx` | sheet `Top_Anomaly` (mẫu kiểm toán, tô màu) và `All_Scored` (toàn bộ) |
| `outputs/figures/*.png` | Benford, phân phối số tiền, loss của AE, latent 3D, sai số khôi phục, SHAP |

Màu trong `Top_Anomaly`: đỏ đậm = GLOBAL ≥ 3/4 phiếu · cam = LOCAL ≥ 3/4 phiếu · vàng = 2/4 phiếu · hồng = bút toán âm.

## 6. Kết quả tham chiếu

Seed 42, 175 epoch, đầy đủ bước 6 (CPU, ≈ 5,7 phút khi bỏ SHAP).

| Mô hình | AUC (trung bình ± std, 5 seed) | Trọng số consensus |
|---|---|---|
| Isolation Forest | 0.702 ± 0.010 | 0.23 |
| LOF | 0.612 ± 0.018 | 0.13 |
| KMeans | 0.622 ± 0.010 | 0.14 |
| Autoencoder | **0.950 ± 0.011** | 0.51 |
| Consensus | 0.886 ± 0.009 | — |

recall@5% = 0.528 · Benford: chi² = 1132.4, p < 0.001 (lệch có ý nghĩa) · Mẫu kiểm toán: 101 bút toán.
Số liệu có thể lệch nhẹ nếu khác phiên bản thư viện.

## 7. Tính tái lập và kiểm thử

- Mọi nguồn ngẫu nhiên đều có seed (`--seed`, mặc định 42): `numpy`, `torch`, `random_state` của scikit-learn,
  và lớp MUS. Seed của torch được đặt lại ngay trước khi huấn luyện Autoencoder.
- Cùng phiên bản thư viện và cùng CPU thì kết quả giống hệt. Khác phiên bản `torch`/`scikit-learn` có thể lệch rất nhỏ
  ở điểm Autoencoder. L1 và L2 là tất định; L3 (MUS) phụ thuộc seed.
- Chạy kiểm thử:

```bash
python -m pytest -q
```

## 8. Hạn chế

1. AUC đo trên nhãn **giả lập**, không phải gian lận thật.
2. Bất thường ≠ gian lận — kết quả là cờ để kiểm toán viên xem xét.
3. α = 0.5 là mặc định; bảng sweep α (in ở bước 5) cho thấy α tối ưu phụ thuộc mục tiêu phát hiện.
4. SHAP gộp theo thuộc tính gốc nên mất chi tiết giá trị cụ thể trong one-hot.
5. Dữ liệu 07–11/2022 hạch toán theo TT200/2014; chế độ kế toán đã thay bằng TT99/2025.
