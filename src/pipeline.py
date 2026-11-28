"""Ghép toàn bộ các bước thành một pipeline (tương ứng chạy notebook từ trên xuống)."""
from __future__ import annotations

import os
import time

import numpy as np
import torch

import consensus, data, eda, evaluation, explain, features, models, report, sampling, scoring
from config import Config


def run(cfg: Config) -> dict:
    t_start = time.time()
    # BƯỚC 0 — hạt giống
    np.random.seed(cfg.rng)
    torch.manual_seed(cfg.rng)
    fig_dir = os.path.join(cfg.out_dir, "figures") if cfg.save_figures else None
    os.makedirs(cfg.out_dir, exist_ok=True)

    # BƯỚC 1 — nạp dữ liệu
    print("== BƯỚC 1: nạp dữ liệu ==")
    df = data.load_upcm(cfg.data_path)
    data.summarize(df)

    # BƯỚC 2 — EDA
    print("\n== BƯỚC 2: EDA + Benford ==")
    eda.run_eda(df, fig_dir)

    # BƯỚC 3 — đặc trưng
    print("\n== BƯỚC 3: đặc trưng ==")
    work = features.build_features(df)
    X = features.build_freq_matrix(work)
    X_onehot, ohe_encoders = features.build_onehot_features(work)
    print(f"✓ X_freq {X.shape} | X_onehot {X_onehot.shape}")

    # BƯỚC 4 — 4 mô hình
    print("\n== BƯỚC 4: huấn luyện 4 mô hình ==")
    scores = {}
    scores["IF"] = models.score_isolation_forest(X, cfg.rng)
    scores["LOF"] = models.score_lof(X)
    scores["KMeans"], cluster_sizes = models.score_kmeans(X, cfg.rng)
    print("  Số bút toán mỗi cụm KMeans:", cluster_sizes.tolist())
    clean_mask = models.clean_mask_from_if(scores["IF"])
    print(f"✓ Tập sạch: {clean_mask.sum():,} dòng (bỏ {(~clean_mask).sum():,} dòng IF cao nhất)")
    torch.manual_seed(cfg.rng)  # đặt lại seed ngay trước khi train AE
    print(f"Đang huấn luyện AE: {cfg.ae_epochs} epochs, X_onehot {X_onehot.shape[1]} cột...")
    scores["AE"], encoder_net, decoder_net, ae_losses = models.train_autoencoder(
        X_onehot[clean_mask], X_onehot, cfg.ae_epochs)
    for name, sc in scores.items():
        print(f"  {name:6s}: min={sc.min():.4f}  mean={sc.mean():.4f}  max={sc.max():.4f}")
    if fig_dir:
        scoring.plot_training_curve(ae_losses, fig_dir)

    # BƯỚC 5 — AP / RE / AS
    print("\n== BƯỚC 5: AP, RE, AS ==")
    ap, re, ap_t, re_t = scoring.add_scores(work, scores["AE"], cfg.alpha)
    sweep = scoring.alpha_sweep(ap, re, ap_t, re_t, cfg.alpha)
    if fig_dir:
        scoring.plot_latent_and_re(work, X_onehot, encoder_net, scores["AE"], fig_dir)

    # BƯỚC 6 — đánh giá bằng bất thường giả lập
    eval_results = None
    if cfg.run_eval:
        print("\n== BƯỚC 6: đánh giá (chậm) ==")
        eval_results = evaluation.evaluate_models(
            work, ohe_encoders, cfg.rng, cfg.ae_epochs, seeds=cfg.eval_seeds)
        print(evaluation.results_table(eval_results))

    # BƯỚC 7 — consensus
    print("\n== BƯỚC 7: consensus ==")
    if eval_results is not None:
        W = consensus.model_weights(eval_results)
    else:
        W = consensus.equal_weights()
        print("(bỏ qua BƯỚC 6 → dùng trọng số đều)")
    print("Trọng số:", {m: round(v, 2) for m, v in W.items()})
    consensus.add_consensus(work, scores, W, cfg.topq)
    print("Phân bố số phiếu:", work["votes"].value_counts().sort_index().to_dict())

    # BƯỚC 8 — SHAP
    print("\n== BƯỚC 8: giải thích ==")
    if cfg.run_shap and explain.HAS_SHAP:
        names = explain.onehot_feature_names(ohe_encoders)
        n_review = explain.estimate_review_size(work, cfg.n_mus)
        shap_values, top_positions = explain.compute_shap(
            work, X_onehot, encoder_net, decoder_net, n_review, cfg.shap_nsamples)
        if fig_dir:
            explain.plot_shap_importance(shap_values, names, n_review, fig_dir)
        explain.assign_reasons(work, shap_values, top_positions, names)
    else:
        if cfg.run_shap:
            print("SHAP chưa cài (pip install shap) — dùng lý do 'proxy' thay thế.")
        explain.assign_reasons(work)

    # BƯỚC 9 — chọn mẫu và xuất báo cáo
    print("\n== BƯỚC 9: chọn mẫu kiểm toán ==")
    sample = sampling.select_audit_sample(work, cfg.rng, cfg.n_mus)
    sampling.print_top(sample["review_list"], 10)
    out_path = report.export_report(sample["output"], sample["review_list"], cfg.out_dir, cfg.out_xlsx)

    print(f"\n✓ Pipeline hoàn tất sau {(time.time()-t_start)/60:.1f} phút.")
    return {"work": work, "scores": scores, "eval_results": eval_results, "sweep": sweep,
            "weights": W, "report_path": out_path, **sample}
