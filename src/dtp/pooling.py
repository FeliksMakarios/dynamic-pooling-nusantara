"""Pooling (downsample) dan upsampling untuk segmen dengan panjang bervariasi.

Penjelasan sederhana ada di docs/04-komponen-inti.md bagian 1.

Konvensi di seluruh paket dtp:
- Tensor berbentuk batch-first: h adalah (B, L, D).
- b adalah tensor (B, L) bernilai 0 atau 1. b[:, t] = 1 berarti segmen DITUTUP
  setelah karakter t, jadi karakter t adalah anggota terakhir segmennya.
- Untuk Gumbel, b bisa membawa gradien straight-through. Nilainya tetap tepat
  0 atau 1, tetapi turunannya terhadap logit boundary predictor tidak nol.
  Gradien itu masuk lewat downsample saja, sama seperti kode resmi (lihat upsample).

Ditulis ulang dari Bagian 3.2 makalah (Nawrot et al., 2023). Trik "1 - selisih"
untuk meloloskan gradien ke b mengikuti ide yang sama dengan kode resmi,
tetapi implementasinya ditulis sendiri.
"""

from __future__ import annotations

import torch


def _membership(index: torch.Tensor, n_groups: int) -> torch.Tensor:
    """Matriks keanggotaan (B, L, n_groups): bernilai 1 di kolom index[b, t], 0 di tempat lain.

    index adalah tensor float (B, L) yang nilainya bilangan bulat tetapi membawa
    gradien terhadap b. Kita bentuk diff = j - index. Sel yang benar adalah sel
    dengan diff == 0, dan di sel itu kita isi 1 - diff. Secara numerik isinya 1,
    tetapi turunannya terhadap index adalah +1, sehingga gradien bisa mengalir
    ke b lewat cumsum. Di sel lain isinya 0 tanpa gradien.
    """
    groups = torch.arange(n_groups, device=index.device, dtype=index.dtype)
    diff = groups.view(1, 1, -1) - index.unsqueeze(-1)          # (B, L, G)
    hit = diff.detach() == 0
    return torch.where(hit, 1.0 - diff, torch.zeros_like(diff))


def downsample(h: torch.Tensor, b: torch.Tensor, null_group: torch.Tensor) -> torch.Tensor:
    """Rata-ratakan karakter dalam setiap segmen yang sudah selesai.

    Args:
        h: (B, L, D) representasi dari blok pertama.
        b: (B, L) batas segmen, 0 atau 1.
        null_group: (D,) vektor yang dipelajari, menjadi posisi 0 urutan pendek.

    Returns:
        s: (B, S + 1, D) dengan S = jumlah segmen selesai terbanyak dalam batch.
           s[:, 0] adalah null group. s[:, j] untuk j >= 1 adalah rata-rata segmen
           ke-j. Baris dengan segmen lebih sedikit diisi nol di ujung. Posisi isian
           itu tidak pernah dibaca oleh upsample, dan karena atensi di blok tengah
           kausal, posisi asli juga tidak pernah melihatnya.
    """
    B, L, D = h.shape
    b = b.to(h.dtype)
    # Nomor segmen (mulai 0) untuk setiap karakter: jumlah batas SEBELUM t.
    seg = b.cumsum(dim=1) - b                                    # (B, L)
    n_closed = int(b.detach().sum(dim=1).max().item())
    null = null_group.view(1, 1, D).expand(B, 1, D)
    if n_closed == 0:
        return null.contiguous()
    # Karakter di segmen terakhir yang belum ditutup (seg == n_closed) tidak masuk
    # kolom mana pun. Representasinya memang tidak pernah dibutuhkan.
    m = _membership(seg, n_closed)                               # (B, L, S)
    m = m / (m.sum(dim=1, keepdim=True) + 1e-9)                  # rata-rata per kolom
    pooled = torch.einsum("bls,bld->bsd", m, h)                  # (B, S, D)
    return torch.cat([null, pooled], dim=1)


def upsample(s: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Kembalikan urutan pendek ke panjang karakter tanpa membocorkan masa depan.

    Karakter t menerima s[:, m_t] dengan m_t = jumlah batas sampai dan TERMASUK t.
    - Karakter yang bukan penutup segmen menerima segmen selesai sebelumnya
      (atau null group bila belum ada).
    - Karakter penutup segmen menerima segmennya sendiri. Ini aman karena seluruh
      isi segmen itu ada di posisi <= t.

    Args:
        s: (B, S + 1, D) keluaran blok tengah.
        b: (B, L) batas yang SAMA dengan yang dipakai downsample.

    Returns:
        (B, L, D)
    """
    b = b.to(s.dtype)
    # idx dilepas dari graf gradien. Kode resmi menormalkan matriks upsample per
    # baris (v / v), yang secara numerik 1 dan gradiennya terhadap b praktis nol.
    # Tanpa ini, gradien ke b_i menjadi jumlah atas SEMUA posisi t >= i, sehingga
    # membesar seiring panjang urutan dan mengalahkan prior Binomial. Pada L = 2048
    # itu membuat jumlah batas Gumbel melonjak antara "semua posisi" dan "tidak ada".
    # Gradien ke b tetap mengalir lewat downsample (rata-rata per segmen).
    idx = b.detach().cumsum(dim=1)                               # (B, L), nilai 0..S
    m = _membership(idx, s.size(1))                              # (B, L, S + 1)
    return torch.einsum("bls,bsd->bld", m, s)


def shortening_factor(b: torch.Tensor) -> float:
    """SF = panjang asli / panjang pendek, dijumlahkan atas batch.

    Panjang pendek dihitung sebagai jumlah batas + 1 (null group) per baris,
    sama dengan panjang urutan yang benar-benar diproses blok tengah bila tidak
    ada isian.
    """
    b = b.detach()
    return b.numel() / (b.sum() + b.size(0)).item()
