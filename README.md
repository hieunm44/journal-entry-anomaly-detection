# Journal Entry Anomaly Detection — Phát hiện bút toán bất thường trong sổ nhật ký (UPCM)

Pipeline phát hiện **bút toán bất thường** (không phải kết luận gian lận) trên sổ nhật ký kế toán `upcm_org.xlsx`
(4.218 dòng, 07–11/2022), rồi chọn **mẫu kiểm toán** để kiểm toán viên xem xét.

Phiên bản: **v3.1** — chuyển từ notebook `fraud_detection_v3_1_tung_buoc.ipynb` sang các module Python.
Kết quả của bản `.py` đã được đối chiếu với notebook gốc (xem [Kiểm chứng](#kiểm-chứng-tính-tái-lập)).

**Tài liệu tham khảo:** Schreyer et al. (2017, arXiv:1709.05254); Schreyer & Sattarov (GTC 2018);
Bakumenko & Elragal (2022).

---

## 1. Ý tưởng tổng quát

```
Excel ─► BƯỚC 1 nạp & làm sạch ─► BƯỚC 2 EDA + Benford
      ─► BƯỚC 3 đặc trưng: X_freq (16 cột, RobustScaler) + X_onehot (~239 cột, [0,1])
      ─► BƯỚC 4 bốn mô hình:  Isolation Forest, LOF, KMeans (trên X_freq)   ─┐
                              Autoencoder PyTorch (trên X_onehot)            ─┤ điểm bất thường
      ─► BƯỚC 5 AP (độ hiếm thuộc tính), RE (sai số khôi phục), AS = α·RE + (1−α)·AP
                 → phân loại GLOBAL / LOCAL / normal
      ─► BƯỚC 6 đánh giá bằng bất thường giả lập (5 seed): AUC, recall@5%
      ─► BƯỚC 7 consensus: trọng số mô hình ∝ (AUC − 0.5), mỗi mô hình bỏ phiếu top 5%
      ─► BƯỚC 8 SHAP: lý do từng bút toán (top 3 thuộc tính)
      ─► BƯỚC 9 mẫu kiểm toán 3 lớp (ISA 240 / ISA 530) ─► Excel tô màu
```

Mẫu kiểm toán gồm: **L1** toàn bộ bút toán ≥ 3/4 phiếu; **L2** số tiền ≥ mean + 2·std; **L3** MUS
(chọn ngẫu nhiên, xác suất ∝ |VND|, tối đa 30 dòng).

## 2. Cấu trúc thư mục

```
journal-entry-anomaly-detection/
├── README.md
├── requirements.txt          # phiên bản tối thiểu
├── requirements-lock.txt     # phiên bản chính xác đã kiểm chứng
├── pytest.ini
├── data/                     # ĐẶT upcm_org.xlsx Ở ĐÂY (không commit, xem mục 4)
├── src/                      # các module (import trực tiếp, không có package lồng nhau)
│   ├── main.py               # điểm vào dòng lệnh
│   ├── pipeline.py           # ghép các bước, đúng thứ tự notebook
│   ├── config.py             # tham số + danh sách cột (ô 0.2)
│   ├── data.py               # BƯỚC 1
│   ├── eda.py                # BƯỚC 2
│   ├── features.py           # BƯỚC 3
│   ├── models.py             # BƯỚC 4
│   ├── scoring.py            # BƯỚC 5
│   ├── evaluation.py         # BƯỚC 6
│   ├── consensus.py          # BƯỚC 7
│   ├── explain.py            # BƯỚC 8
│   ├── sampling.py           # BƯỚC 9.1–9.6
│   └── report.py             # BƯỚC 9.7
├── notebooks/                # notebook gốc (đã xoá output) — để tham khảo
├── tests/                    # kiểm thử đơn vị
└── outputs/                  # kết quả chạy (không commit)
```

## 3. Cài đặt

Yêu cầu: Python ≥ 3.10 (đã chạy ở 3.13.11, Linux). Không cần GPU — Autoencoder rất nhỏ, chạy CPU.

```bash
git clone <repo-url> journal-entry-anomaly-detection && cd journal-entry-anomaly-detection
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate

# Cách A — đúng phiên bản đã kiểm chứng (khuyến nghị để tái lập số liệu)
pip install -r requirements-lock.txt

# Cách B — phiên bản mới hơn
pip install -r requirements.txt
```

> **pandas 3.x:** đổi cách `.astype(str)` xử lý ô trống. Code tự bật `future.infer_string=False`
> để giữ hành vi pandas 2 (xem `src/data.py`), nhưng bản đã kiểm chứng là pandas 2.3.3.
>
> **SHAP:** nếu không cài `shap`, pipeline vẫn chạy và dùng lý do "proxy" (độ trễ, z-score, số tiền)
> thay cho SHAP → cột `Lý Do (SHAP)` sẽ khác.

## 4. Dữ liệu

File đầu vào: `data/upcm_org.xlsx` — sổ nhật ký, 4.218 dòng × 15 cột. **Không nằm trong git** (dữ liệu kế toán thật);
hãy sao chép file vào `data/` hoặc truyền `--data`.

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

Tên cột có thể thừa dấu cách (vd `UPC Dr `) — code đã tự `strip()`.

## 5. Chạy

```bash
# Chạy đầy đủ (mặc định: 175 epoch, đánh giá 5 seed, SHAP)
python src/main.py --data data/upcm_org.xlsx --out outputs

# Chạy nhanh để thử (bỏ các bước chậm)
python src/main.py --epochs 20 --skip-eval --skip-shap
```

| Tuỳ chọn | Mặc định | Ý nghĩa |
|---|---|---|
| `--data` | `data/upcm_org.xlsx` | file Excel đầu vào |
| `--out` | `outputs` | thư mục kết quả |
| `--seed` | 42 | hạt giống ngẫu nhiên |
| `--epochs` | 175 | epoch của Autoencoder |
| `--topq` | 0.05 | mỗi mô hình gắn cờ top 5% |
| `--alpha` | 0.5 | trọng số RE trong AS = α·RE + (1−α)·AP |
| `--skip-eval` | — | bỏ BƯỚC 6 → consensus dùng trọng số đều (0.25/mô hình) |
| `--skip-shap` | — | bỏ BƯỚC 8 → lý do "proxy" |
| `--no-figures` | — | không lưu biểu đồ |

Gọi từ code:

```python
import sys; sys.path.insert(0, "src")
from config import Config
from pipeline import run
result = run(Config(data_path="data/upcm_org.xlsx", ae_epochs=175))
result["review_list"]   # DataFrame mẫu kiểm toán
```

Thời gian tham khảo (CPU): Autoencoder vài phút · BƯỚC 6 (5 seed × train lại 4 mô hình) 5–15 phút ·
SHAP 5–15 phút. Tất cả các mốc này được in ra trong lúc chạy.

### Kết quả

| File | Nội dung |
|---|---|
| `outputs/v3_1_anomaly_report.xlsx` | sheet `Top_Anomaly` (mẫu kiểm toán, tô màu) và `All_Scored` (toàn bộ) |
| `outputs/figures/*.png` | Benford, phân phối số tiền, loss của AE, latent 3D, RE, SHAP |

Màu trong `Top_Anomaly`: đỏ đậm = GLOBAL ≥ 3/4 phiếu · cam = LOCAL ≥ 3/4 phiếu · vàng = 2/4 phiếu · hồng = bút toán âm.

## 6. Kiểm chứng tính tái lập

- Mọi nguồn ngẫu nhiên đều có seed (`--seed`, mặc định 42): `numpy`, `torch`, `random_state` của sklearn,
  MUS. Torch được **đặt lại seed ngay trước khi huấn luyện Autoencoder** (đúng như notebook).
- **Đối chiếu với notebook gốc** (12 epoch, trọng số đều, không SHAP): điểm IF, LOF, KMeans, AE, AP, RE,
  phân loại GLOBAL/LOCAL, số phiếu, consensus và danh sách mẫu kiểm toán **khớp từng giá trị**
  (sai khác lớn nhất ≈ 1e-15).
- `pytest` chạy các kiểm thử đơn vị (đặc trưng, one-hot, tiêm bất thường, AP/phân loại, Benford):

```bash
python -m pytest -q
```

Lưu ý: kết quả khớp tuyệt đối khi cùng phiên bản thư viện và cùng CPU/torch; khác phiên bản `torch`/`scikit-learn`
có thể lệch rất nhỏ ở điểm Autoencoder và thứ hạng sát ngưỡng. Các lớp L1/L2 là tất định;
L3 (MUS) phụ thuộc seed.

## 7. Hạn chế

1. AUC đo trên nhãn **synthetic**, không phải gian lận thật.
2. Bất thường ≠ gian lận — kết quả là cờ để kiểm toán viên xem xét.
3. α = 0.5 là mặc định; bảng sweep α (in ở BƯỚC 5) cho thấy α tối ưu phụ thuộc mục tiêu phát hiện.
4. SHAP gộp theo thuộc tính gốc — mất chi tiết giá trị cụ thể trong one-hot.
5. Dữ liệu 07–11/2022 hạch toán theo TT200/2014; chế độ kế toán đã thay bằng TT99/2025.

## 8. Ánh xạ notebook → module

| Notebook | Module |
|---|---|
| 0.1–0.2 | `config.py` |
| 1.1–1.7 | `data.py` |
| 2.1–2.5 | `eda.py` |
| 3.1–3.5 | `features.py` |
| 4.1–4.9 | `models.py` |
| 5.1–5.7 | `scoring.py` |
| 6.1–6.5 | `evaluation.py` |
| 7.1–7.2 | `consensus.py` |
| 8.1–8.6 | `explain.py` |
| 9.1–9.6 | `sampling.py` |
| 9.7 | `report.py` |

## 9. Kết quả tham chiếu (seed 42, 175 epoch, đầy đủ BƯỚC 6, tổng 5,7 phút trên CPU)

AUC trên bất thường synthetic (trung bình ± std qua 5 seed): IF 0.702 ± 0.010 · LOF 0.612 ± 0.018 ·
KMeans 0.622 ± 0.010 · **AE 0.950 ± 0.011** · Consensus 0.886 ± 0.009 · recall@5% 0.528.
Trọng số consensus ≈ IF 0.23 / LOF 0.13 / KMeans 0.14 / AE 0.51. Mẫu kiểm toán 101 bút toán.
Benford: chi² = 1132.4, p < 0.001 (lệch có ý nghĩa). Số liệu của bạn có thể lệch nhẹ nếu khác phiên bản thư viện.
