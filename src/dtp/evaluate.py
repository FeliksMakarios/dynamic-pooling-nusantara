"""Evaluasi BPC dengan jendela geser dan uji kebocoran autoregresif."""

from __future__ import annotations

import math

import numpy as np
import torch

from dtp.data import eval_windows, fixed_boundaries, whitespace_boundaries


def gold_for(model, x: torch.Tensor, fixed_sf: int) -> torch.Tensor | None:
    t = model.cfg.boundary_type
    if t == "whitespace":
        return whitespace_boundaries(x)
    if t == "fixed":
        return fixed_boundaries(x, fixed_sf)
    return None


@torch.no_grad()
def evaluate(model, data: np.ndarray, *, total_len: int = 2048, tgt_len: int = 512,
             batch_size: int = 16, max_windows: int | None = None, fixed_sf: int = 2,
             amp_dtype: torch.dtype | None = torch.bfloat16) -> dict:
    """BPC dan shortening factor pada satu split.

    Setiap karakter dinilai tepat sekali dengan konteks minimal total_len - tgt_len
    (Lampiran B makalah). SF dihitung dari batas pada seluruh jendela.
    """
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    wins = eval_windows(len(data), total_len, tgt_len)
    if max_windows:
        wins = wins[:max_windows]
    nll, n_scored, n_chars, n_groups = 0.0, 0, 0, 0
    use_amp = amp_dtype is not None and device.type == "cuda"
    # Jendela pertama mungkin panjangnya berbeda, jadi diproses sendiri.
    groups = [wins[:1]] + [wins[i:i + batch_size] for i in range(1, len(wins), batch_size)]
    for grp in groups:
        if not grp:
            continue
        x = torch.stack([torch.from_numpy(np.asarray(data[s:e], dtype=np.int64)) for s, e, _ in grp])
        y = torch.stack([torch.from_numpy(np.asarray(data[s + 1:e + 1], dtype=np.int64))
                         for s, e, _ in grp])
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype or torch.float32,
                            enabled=use_amp):
            out = model(x, gold_b=gold_for(model, x, fixed_sf))
        k = grp[0][2]
        logp = torch.log_softmax(out["logits"][:, -k:].float(), dim=-1)
        nll -= logp.gather(-1, y[:, -k:, None]).sum().item()
        n_scored += y[:, -k:].numel()
        b = out["boundaries"]
        n_chars += x.numel()
        n_groups += (x.size(0) * x.size(1)) if b is None else (b.sum().item() + x.size(0))
    if was_training:
        model.train()
    return {"bpc": nll / n_scored / math.log(2), "sf": n_chars / n_groups,
            "n_scored": n_scored, "n_windows": len(wins)}


@torch.no_grad()
def autoregressive_leak(model, vocab_size: int, length: int = 96, batch: int = 2,
                        fixed_sf: int = 2, seed: int = 0) -> float:
    """Ubah karakter di posisi t, pastikan logit di posisi < t tidak berubah.

    Mengembalikan selisih absolut terbesar di posisi < t atas beberapa t.
    Nilai 0 (atau sekecil galat float) berarti tidak ada kebocoran informasi
    dari masa depan, termasuk lewat boundary predictor dan upsampling.
    """
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(1, vocab_size, (batch, length), generator=g)
    x[:, 3::5] = 0                                   # sisipkan spasi agar ada segmen
    x = x.to(device)
    base = model(x, gold_b=gold_for(model, x, fixed_sf))["logits"]
    worst = 0.0
    for t in range(1, length, max(1, length // 12)):
        x2 = x.clone()
        x2[:, t:] = torch.randint(0, vocab_size, (batch, length - t), generator=g).to(device)
        out = model(x2, gold_b=gold_for(model, x2, fixed_sf))["logits"]
        worst = max(worst, (out[:, :t] - base[:, :t]).abs().max().item())
    if was_training:
        model.train()
    return worst
