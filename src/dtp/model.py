"""Hourglass Transformer dengan pooling dinamis (Dynamic Token Pooling).

Penjelasan alur ada di docs/01-ringkasan-makalah.md bagian 2 dan
docs/04-komponen-inti.md. Arsitektur mengikuti Bagian 4.2 makalah:
post-norm, GELU, atensi relatif Transformer-XL (Dai et al., 2019), blok
[pra, tengah, pasca] = [2, 8, 2], d_model 512, 8 head, FFN 2048.

Ada satu opsi tambahan yang TIDAK ada di makalah: attn="rope" memakai RoPE dan
F.scaled_dot_product_attention (flash attention di A100). Lebih cepat, tetapi
hasilnya bukan reproduksi persis. Default tetap attn="rel".
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from dtp.boundary import (
    BoundaryPredictor,
    binomial_prior_loss,
    boundary_stats,
    entropy_spike_targets,
    gumbel_sigmoid,
    supervised_boundary_loss,
)
from dtp.pooling import downsample, shortening_factor, upsample

BOUNDARY_TYPES = ("none", "fixed", "whitespace", "unigram", "entropy", "gumbel")
LEARNED = ("unigram", "entropy", "gumbel")


@dataclass
class ModelConfig:
    vocab_size: int = 28
    d_model: int = 512
    n_head: int = 8
    d_head: int = 64
    d_inner: int = 2048
    dropout: float = 0.1
    dropatt: float = 0.1
    layers: tuple[int, int, int] = (2, 8, 2)
    attn: str = "rel"                  # "rel" (makalah) atau "rope" (cepat)
    boundary_type: str = "none"
    temperature: float = 0.5           # Gumbel tau
    prior: float = 0.2                 # Gumbel alpha
    entropy_window: int = 2            # k untuk entropy spikes
    bce_on_probs: bool = False         # True = tiru kuirk kode resmi
    gumbel_eval: str = "threshold"     # "threshold" (makalah) atau "sample" (kode resmi)
    space_id: int = 0                  # id karakter spasi, untuk statistik batas
    init_std: float = 0.02
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        self.layers = tuple(self.layers)
        assert self.boundary_type in BOUNDARY_TYPES, self.boundary_type
        if self.boundary_type == "none":
            assert self.layers[1] == 0 and self.layers[2] == 0, "vanilla: layers = (N, 0, 0)"


# --------------------------------------------------------------------- atensi

class RelativeMultiHeadAttention(nn.Module):
    """Atensi relatif Transformer-XL tanpa memori, post-norm.

    Skor(i, j) = (q_i + u) . k_j  +  (q_i + v) . r_{i-j}
                 \\___ konten ___/    \\___ posisi relatif ___/
    u (r_w_bias) dan v (r_r_bias) dibagi oleh semua lapisan, seperti kode NVIDIA.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.h, self.dh = cfg.n_head, cfg.d_head
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.n_head * cfg.d_head)
        self.r_net = nn.Linear(cfg.d_model, cfg.n_head * cfg.d_head, bias=False)
        self.o = nn.Linear(cfg.n_head * cfg.d_head, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.dropatt = nn.Dropout(cfg.dropatt)
        self.ln = nn.LayerNorm(cfg.d_model)
        self.scale = cfg.d_head ** -0.5

    @staticmethod
    def rel_shift(x: torch.Tensor) -> torch.Tensor:
        """Geser setiap baris i ke kiri sejauh (L - 1 - i) agar kolom j berisi jarak i - j.

        Trik Transformer-XL: tambah satu kolom nol di kiri, ubah bentuk, buang
        baris pertama. Entri untuk j > i menjadi sampah, tetapi ditutup mask kausal.
        """
        B, H, Q, K = x.shape
        x = F.pad(x, (1, 0))                                     # (B, H, Q, K + 1)
        x = x.view(B, H, K + 1, Q)[:, :, 1:]                     # buang baris pertama
        return x.reshape(B, H, Q, K)

    def forward(self, x, pos_emb, r_w_bias, r_r_bias, mask):
        B, L, _ = x.shape
        q, k, v = self.qkv(x).view(B, L, 3, self.h, self.dh).unbind(2)
        r = self.r_net(pos_emb).view(L, self.h, self.dh)
        ac = torch.einsum("bihd,bjhd->bhij", q + r_w_bias, k)
        bd = self.rel_shift(torch.einsum("bihd,jhd->bhij", q + r_r_bias, r))
        score = (ac + bd) * self.scale
        score = score.float().masked_fill(mask, float("-inf"))
        prob = self.dropatt(score.softmax(dim=-1).to(v.dtype))
        out = torch.einsum("bhij,bjhd->bihd", prob, v).reshape(B, L, self.h * self.dh)
        return self.ln(x + self.drop(self.o(out)))


class RopeMultiHeadAttention(nn.Module):
    """Alternatif cepat: RoPE + scaled_dot_product_attention kausal. Post-norm."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.h, self.dh = cfg.n_head, cfg.d_head
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.n_head * cfg.d_head)
        self.o = nn.Linear(cfg.n_head * cfg.d_head, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.p_att = cfg.dropatt
        self.ln = nn.LayerNorm(cfg.d_model)
        inv = 1.0 / (10000 ** (torch.arange(0, cfg.d_head, 2).float() / cfg.d_head))
        self.register_buffer("inv_freq", inv, persistent=False)

    def rope(self, x):
        L = x.size(2)
        t = torch.arange(L, device=x.device, dtype=torch.float32)
        f = torch.outer(t, self.inv_freq)
        cos, sin = f.cos().to(x.dtype), f.sin().to(x.dtype)
        x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)

    def forward(self, x, pos_emb, r_w_bias, r_r_bias, mask):
        B, L, _ = x.shape
        q, k, v = self.qkv(x).view(B, L, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        q, k = self.rope(q), self.rope(k)
        out = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.p_att if self.training else 0.0)
        out = out.transpose(1, 2).reshape(B, L, self.h * self.dh)
        return self.ln(x + self.drop(self.o(out)))


class FeedForward(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_inner), nn.GELU(), nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_inner, cfg.d_model), nn.Dropout(cfg.dropout))
        self.ln = nn.LayerNorm(cfg.d_model)

    def forward(self, x):
        return self.ln(x + self.net(x))


class Layer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        attn_cls = RelativeMultiHeadAttention if cfg.attn == "rel" else RopeMultiHeadAttention
        self.attn = attn_cls(cfg)
        self.ff = FeedForward(cfg)

    def forward(self, x, pos_emb, r_w_bias, r_r_bias, mask):
        return self.ff(self.attn(x, pos_emb, r_w_bias, r_r_bias, mask))


class Block(nn.Module):
    """Tumpukan lapisan yang berbagi embedding posisi untuk panjang input saat ini."""

    def __init__(self, cfg: ModelConfig, n_layers: int):
        super().__init__()
        self.layers = nn.ModuleList([Layer(cfg) for _ in range(n_layers)])
        self.drop = nn.Dropout(cfg.dropout)
        inv = 1.0 / (10000 ** (torch.arange(0.0, cfg.d_model, 2.0) / cfg.d_model))
        self.register_buffer("inv_freq", inv, persistent=False)

    def forward(self, x, r_w_bias, r_r_bias):
        L = x.size(1)
        pos = torch.arange(L - 1, -1, -1.0, device=x.device)    # jarak L-1 .. 0
        f = torch.outer(pos, self.inv_freq)
        pos_emb = self.drop(torch.cat([f.sin(), f.cos()], dim=-1).to(x.dtype))
        mask = torch.triu(torch.ones(L, L, dtype=torch.bool, device=x.device), diagonal=1)
        for layer in self.layers:
            x = layer(x, pos_emb, r_w_bias, r_r_bias, mask)
        return x


# --------------------------------------------------------------------- model

class HourglassLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        pre, mid, post = cfg.layers
        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.r_w_bias = nn.Parameter(torch.zeros(cfg.n_head, cfg.d_head))
        self.r_r_bias = nn.Parameter(torch.zeros(cfg.n_head, cfg.d_head))
        self.pre = Block(cfg, pre)
        self.shorten = cfg.boundary_type != "none"
        if self.shorten:
            self.mid = Block(cfg, mid)
            self.post = Block(cfg, post)
            self.null_group = nn.Parameter(torch.zeros(cfg.d_model))
            self.down_ln = nn.LayerNorm(cfg.d_model)
            if cfg.boundary_type in LEARNED:
                self.bp = BoundaryPredictor(cfg.d_model, cfg.d_inner)
        self.out = nn.Linear(cfg.d_model, cfg.vocab_size)
        self.apply(self._init)
        nn.init.normal_(self.r_w_bias, 0.0, cfg.init_std)
        nn.init.normal_(self.r_r_bias, 0.0, cfg.init_std)
        if self.shorten:
            nn.init.normal_(self.null_group, 0.0, 1.0)

    def _init(self, m):
        # Mengikuti inisialisasi NVIDIA Transformer-XL yang dipakai makalah.
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, self.cfg.init_std)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.normal_(m.weight, 1.0, self.cfg.init_std)
            nn.init.zeros_(m.bias)

    # ------------------------------------------------------------------

    def _boundaries(self, h, gold_b):
        """Kembalikan (b keras untuk pooling, logit predictor atau None)."""
        t = self.cfg.boundary_type
        if t in ("fixed", "whitespace"):
            return gold_b.to(h.dtype), None
        logit = self.bp(h)
        if t == "gumbel" and (self.training or self.cfg.gumbel_eval == "sample"):
            _, b = gumbel_sigmoid(logit, self.cfg.temperature)
        else:
            b = (logit > 0).float()           # sigmoid(logit) > 0.5, tanpa gradien
        return b, logit

    def forward(self, x, y=None, gold_b=None):
        """
        Args:
            x: (B, L) id karakter input.
            y: (B, L) id karakter target (x digeser satu), atau None.
            gold_b: (B, L) batas dari data (fixed, whitespace, unigram), atau None.
        Returns:
            dict dengan logits, dan bila y diberikan: loss, lm_loss, b_loss, stats.
        """
        h = self.pre(self.drop(self.emb(x)), self.r_w_bias, self.r_r_bias)
        b = logit_b = None
        if self.shorten:
            residual = h
            b, logit_b = self._boundaries(h, gold_b)
            s = self.down_ln(downsample(h, b, self.null_group))
            s = self.mid(s, self.r_w_bias, self.r_r_bias)
            h = self.post(upsample(s, b) + residual, self.r_w_bias, self.r_r_bias)
        logits = self.out(h)
        result = {"logits": logits, "boundaries": b}
        if y is None:
            return result

        lm_loss = F.cross_entropy(logits.float().flatten(0, 1), y.flatten())
        b_loss = torch.zeros((), device=x.device)
        t = self.cfg.boundary_type
        if t == "gumbel":
            b_loss = binomial_prior_loss(b, self.cfg.prior)
        elif t == "unigram":
            b_loss = supervised_boundary_loss(logit_b, gold_b, self.cfg.bce_on_probs)
        elif t == "entropy":
            target = entropy_spike_targets(logits, self.cfg.entropy_window)
            b_loss = supervised_boundary_loss(logit_b, target, self.cfg.bce_on_probs)

        stats = {"lm_loss": lm_loss.item(), "b_loss": b_loss.item()}
        if self.shorten:
            stats["sf"] = shortening_factor(b)
            stats["p_boundary"] = b.detach().float().mean().item()
            stats.update({f"ws_{k}": v for k, v in
                          boundary_stats(b, x == self.cfg.space_id).items()})
        result.update(loss=lm_loss + b_loss, lm_loss=lm_loss, b_loss=b_loss, stats=stats)
        return result
