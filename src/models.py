"""BƯỚC 4 — 4 mô hình phát hiện bất thường: Isolation Forest, LOF, KMeans, Autoencoder."""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from torch.utils.data import DataLoader, TensorDataset


def _block(a, b, dropout_p):
    layer = nn.Linear(a, b)
    nn.init.xavier_uniform_(layer.weight)
    return nn.Sequential(layer, nn.LeakyReLU(0.4, inplace=True), nn.Dropout(dropout_p))


class Encoder(nn.Module):
    """Nén bút toán: n_in → 128 → 64 → 32 → 3."""

    def __init__(self, n_in, hidden=(128, 64, 32), dropout_p=0.1):
        super().__init__()
        dims = [n_in] + list(hidden)
        self.net = nn.Sequential(*[_block(dims[i], dims[i + 1], dropout_p) for i in range(len(dims) - 1)])
        self.bottleneck = nn.Linear(hidden[-1], 3)
        nn.init.xavier_uniform_(self.bottleneck.weight)
        self.act_bn = nn.LeakyReLU(0.4, inplace=True)

    def forward(self, x):
        return self.act_bn(self.bottleneck(self.net(x)))


class Decoder(nn.Module):
    """Giải nén: 3 → 32 → 64 → 128 → n_out (gương soi của Encoder)."""

    def __init__(self, n_out, hidden=(32, 64, 128), dropout_p=0.1):
        super().__init__()
        dims = [3] + list(hidden)
        self.net = nn.Sequential(*[_block(dims[i], dims[i + 1], dropout_p) for i in range(len(dims) - 1)])
        # Tầng ra KHÔNG có activation — raw logits cho BCEWithLogitsLoss
        self.out = nn.Linear(hidden[-1], n_out)
        nn.init.xavier_uniform_(self.out.weight)

    def forward(self, x):
        return self.out(self.net(x))


def train_autoencoder(Xm_clean, Xm_full, n_epochs, batch_size=64, lr=1e-3, hidden_enc=(128, 64, 32)):
    """Học trên tập sạch, chấm điểm RE (BCE trung bình theo dòng) trên toàn bộ."""
    n_in = Xm_clean.shape[1]
    encoder_net = Encoder(n_in, hidden=hidden_enc)
    decoder_net = Decoder(n_in, hidden=tuple(reversed(hidden_enc)))

    loss_fn = nn.BCEWithLogitsLoss(reduction="mean")
    enc_opt = torch.optim.Adam(encoder_net.parameters(), lr=lr)
    dec_opt = torch.optim.Adam(decoder_net.parameters(), lr=lr)

    loader = DataLoader(TensorDataset(torch.FloatTensor(Xm_clean)), batch_size=batch_size, shuffle=True)

    epoch_losses = []
    encoder_net.train(); decoder_net.train()
    t0 = time.time()
    for epoch in range(n_epochs):
        batch_losses = []
        for (batch,) in loader:
            recon = decoder_net(encoder_net(batch))
            loss = loss_fn(recon, batch)
            dec_opt.zero_grad(); enc_opt.zero_grad()
            loss.backward()
            dec_opt.step(); enc_opt.step()
            batch_losses.append(loss.item())
        epoch_losses.append(np.mean(batch_losses))
        if (epoch + 1) % 25 == 0:
            print(f"  Epoch [{epoch+1:03d}/{n_epochs}]  BCE loss: {epoch_losses[-1]:.6f}  ({time.time()-t0:.0f}s)")

    tensor_full = torch.FloatTensor(Xm_full)
    encoder_net.eval(); decoder_net.eval()
    with torch.no_grad():
        recon_full = decoder_net(encoder_net(tensor_full))
        loss_rows = nn.BCEWithLogitsLoss(reduction="none")(recon_full, tensor_full)
        re_scores = loss_rows.mean(dim=1).numpy()
    return re_scores, encoder_net, decoder_net, epoch_losses


def score_isolation_forest(X, rng):
    """Điểm càng cao = càng bất thường."""
    ifo = IsolationForest(n_estimators=300, contamination="auto", random_state=rng)
    ifo.fit(X)
    return -ifo.score_samples(X)


def score_lof(X):
    lof = LocalOutlierFactor(n_neighbors=20)
    lof.fit_predict(X)
    return -lof.negative_outlier_factor_


def score_kmeans(X, rng):
    """Điểm = khoảng cách tới tâm cụm gần nhất (8 cụm). Trả thêm số bút toán mỗi cụm."""
    km = KMeans(n_clusters=8, random_state=rng, n_init=10)
    km.fit(X)
    return km.transform(X).min(axis=1), np.bincount(km.labels_)


def clean_mask_from_if(if_scores, drop_q=0.95):
    """Tập "sạch" cho Autoencoder: bỏ 5% bút toán có điểm IF cao nhất."""
    return if_scores < np.quantile(if_scores, drop_q)


def fit_detectors(X_freq, X_onehot, rng, ae_epochs):
    """Chạy cả 4 mô hình một lượt (dùng ở bước đánh giá)."""
    sc = {}
    sc["IF"] = score_isolation_forest(X_freq, rng)
    sc["LOF"] = score_lof(X_freq)
    sc["KMeans"], _ = score_kmeans(X_freq, rng)
    mask = clean_mask_from_if(sc["IF"])
    sc["AE"], enc_net, dec_net, losses = train_autoencoder(X_onehot[mask], X_onehot, ae_epochs)
    return sc, enc_net, dec_net, losses
