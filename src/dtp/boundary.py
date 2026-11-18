"""Boundary predictor, Gumbel-Sigmoid, prior Binomial, dan target entropy spikes.

Penjelasan sederhana ada di docs/04-komponen-inti.md bagian 2 sampai 5.
Ditulis ulang dari Bagian 3.1 dan 3.3 makalah.

Satu perbedaan sengaja terhadap kode resmi: kode resmi memasukkan PROBABILITAS
(hasil sigmoid) ke nn.BCEWithLogitsLoss, sehingga sigmoid diterapkan dua kali.
Makalah hanya menyebut "cross-entropy", jadi di sini BCE dihitung pada LOGIT.
Perilaku kode resmi bisa diaktifkan dengan bce_on_probs=True untuk ablasi.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class BoundaryPredictor(nn.Module):
    """MLP 2 lapis: h_t (D) -> logit p(b_t = 1). Sekitar 2 * D * d_inner parameter."""

    def __init__(self, d_model: int, d_inner: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_inner),
            nn.GELU(),
            nn.Linear(d_inner, 1),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # Dihitung dalam float32 agar sigmoid dan noise Gumbel stabil di bawah autocast.
        with torch.autocast(device_type=h.device.type, enabled=False):
            return self.mlp(h.float()).squeeze(-1)               # (B, L)


def gumbel_sigmoid(logits: torch.Tensor, temperature: float,
                   threshold: float = 0.5) -> tuple[torch.Tensor, torch.Tensor]:
    """Sampel Bernoulli yang dilunakkan, lalu dikeraskan dengan straight-through.

    Langkah:
    1. noise logistik: log u - log(1 - u), u ~ Uniform(0, 1). Selisih dua sampel
       Gumbel berdistribusi logistik, maka namanya Gumbel-Sigmoid.
    2. soft = sigmoid((logit + noise) / tau). Untuk tau kecil, soft mendekati 0 atau 1.
    3. hard = 1[soft > threshold]. Ini yang dipakai pooling.
    4. Straight-through: hard - soft.detach() + soft. Nilai maju = hard, gradien
       mundur = gradien soft.

    Returns:
        (soft, hard), keduanya (B, L).
    """
    u = torch.rand_like(logits).clamp_(1e-6, 1 - 1e-6)
    noise = torch.log(u) - torch.log1p(-u)
    soft = torch.sigmoid((logits + noise) / temperature)
    hard = (soft > threshold).to(soft.dtype)
    return soft, hard - soft.detach() + soft


def binomial_prior_loss(hard: torch.Tensor, alpha: float) -> torch.Tensor:
    """-log Binomial(k; L, alpha) / L, dirata-rata atas batch.

    k = jumlah batas per baris (membawa gradien straight-through). Loss minimum
    tercapai saat k sekitar alpha * L, jadi alpha mengatur shortening factor yang
    diharapkan (SF sekitar 1 / alpha). log_prob ditulis eksplisit dengan lgamma
    agar jelas bahwa ia terdiferensiasi terhadap k.
    """
    L = hard.size(-1)
    k = hard.sum(dim=-1)
    log_comb = math.lgamma(L + 1) - torch.lgamma(k + 1) - torch.lgamma(L - k + 1)
    log_prob = log_comb + k * math.log(alpha) + (L - k) * math.log1p(-alpha)
    return -(log_prob / L).mean()


def entropy_spike_targets(logits: torch.Tensor, window: int) -> torch.Tensor:
    """Target batas dari lonjakan entropi prediksi model sendiri (Persamaan 6).

    b_t = 1 jika H_t > H_{t-i} untuk semua i = 1..window. Posisi awal yang belum
    punya tetangga kiri lengkap hanya dibandingkan dengan tetangga yang ada
    (sama dengan kode resmi).

    Args:
        logits: (B, L, V) logit prediksi karakter berikutnya.
    Returns:
        (B, L) float 0/1, tanpa gradien.
    """
    with torch.no_grad():
        logp = F.log_softmax(logits.float(), dim=-1)
        H = -(logp.exp() * logp).sum(dim=-1)                     # (B, L)
        spike = torch.ones_like(H, dtype=torch.bool)
        for i in range(1, window + 1):
            spike[:, i:] &= H[:, i:] > H[:, :-i]
    return spike.float()


def supervised_boundary_loss(logits: torch.Tensor, targets: torch.Tensor,
                             bce_on_probs: bool = False) -> torch.Tensor:
    """BCE antara prediksi boundary predictor dan target (Unigram atau entropy spikes)."""
    inp = torch.sigmoid(logits) if bce_on_probs else logits
    return F.binary_cross_entropy_with_logits(inp, targets.float())


def boundary_stats(pred: torch.Tensor, gold: torch.Tensor) -> dict[str, float]:
    """Precision, recall, F1 batas prediksi terhadap batas acuan (misalnya spasi)."""
    p, g = pred.detach().bool(), gold.detach().bool()
    tp = (p & g).sum().item()
    fp = (p & ~g).sum().item()
    fn = (~p & g).sum().item()
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": prec, "recall": rec, "f1": f1}
