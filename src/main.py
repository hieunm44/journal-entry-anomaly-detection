"""Dòng lệnh: python src/main.py --data data/upcm_org.xlsx --out outputs"""
from __future__ import annotations

import argparse

from config import Config
from pipeline import run


def main(argv=None) -> None:
    d = Config()
    p = argparse.ArgumentParser(prog="journal-entry-anomaly-detection",
                                description="Phát hiện bút toán bất thường trong sổ nhật ký (UPCM).")
    p.add_argument("--data", default=d.data_path, help="đường dẫn file Excel đầu vào")
    p.add_argument("--out", default=d.out_dir, help="thư mục xuất kết quả")
    p.add_argument("--seed", type=int, default=d.rng)
    p.add_argument("--epochs", type=int, default=d.ae_epochs, help="số epoch Autoencoder")
    p.add_argument("--topq", type=float, default=d.topq)
    p.add_argument("--alpha", type=float, default=d.alpha)
    p.add_argument("--skip-eval", action="store_true", help="bỏ BƯỚC 6 (đánh giá synthetic, chậm)")
    p.add_argument("--skip-shap", action="store_true", help="bỏ BƯỚC 8 (SHAP, chậm) → lý do proxy")
    p.add_argument("--no-figures", action="store_true", help="không lưu biểu đồ")
    a = p.parse_args(argv)

    cfg = Config(data_path=a.data, out_dir=a.out, rng=a.seed, ae_epochs=a.epochs, topq=a.topq,
                 alpha=a.alpha, run_eval=not a.skip_eval, run_shap=not a.skip_shap,
                 save_figures=not a.no_figures)
    run(cfg)


if __name__ == "__main__":
    main()
