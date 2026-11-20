"""Data level karakter: kosakata, cleaner ala text8, batas gold, dan iterator.

Format data siap pakai (dibuat oleh scripts/prepare_*.py):
    <dir>/train.npy, valid.npy, test.npy     uint8, id karakter
    <dir>/alphabet.txt (opsional)            kosakata karakter bila berbeda dari ALPHABET
    <dir>/unigram-<V>.train.npy (opsional)   uint8 0/1, batas Unigram selaras dengan train.npy

Iterator latih mengikuti Lampiran B makalah: setiap epoch aliran teks digeser
dengan offset acak, dipotong per tgt_len, lalu urutan potongan diacak. Seluruh
keacakan diturunkan dari (seed, epoch) sehingga pelatihan bisa dilanjutkan tepat
di batch yang sama setelah sesi Colab terputus.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import numpy as np
import torch

# Spasi = id 0 seperti kode resmi. Baris baru dipertahankan seperti cleaner wiki40b resmi.
ALPHABET = " abcdefghijklmnopqrstuvwxyz\n"
SPACE_ID, NEWLINE_ID = 0, len(ALPHABET) - 1
CHAR2ID = {c: i for i, c in enumerate(ALPHABET)}


def make_alphabet(extra: str = "") -> str:
    """Kosakata karakter: ALPHABET dasar lalu huruf khas bahasa di BELAKANGNYA.

    Huruf tambahan ditaruh setelah baris baru agar id spasi (0) dan baris baru (27)
    tetap sama untuk semua bahasa. Model text8 dan wiki40b-id tidak terpengaruh.
    Makalah juga mempertahankan huruf khas setiap bahasa (mis. å, ä, ö untuk Finlandia).
    """
    assert all(c not in ALPHABET for c in extra), extra
    return ALPHABET + extra


def load_alphabet(data_dir: str | Path) -> str:
    """Baca <data_dir>/alphabet.txt bila ada, selain itu ALPHABET dasar."""
    p = Path(data_dir) / "alphabet.txt"
    return p.read_text(encoding="utf-8") if p.exists() else ALPHABET

DIGITS_ID = {"0": "nol", "1": "satu", "2": "dua", "3": "tiga", "4": "empat",
             "5": "lima", "6": "enam", "7": "tujuh", "8": "delapan", "9": "sembilan"}
DIGITS_EN = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
             "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine"}

WIKI40B_MARKERS = ("\n_START_ARTICLE_\n", "\n_START_SECTION_\n", "\n_START_PARAGRAPH_\n",
                   "_NEWLINE_")


# --------------------------------------------------------------------- cleaner

def clean_text8_style(text: str, digits: dict[str, str], keep: str = "") -> str:
    """Praproses ala text8 (Bagian 4.1 makalah), versi bahasa beraksara Latin.

    1. Penanda struktur wiki40b diganti baris baru (seperti cleaner resmi).
    2. Huruf kecil.
    3. Huruf beraksen diuraikan lalu tanda diakritiknya dibuang (ê -> e),
       KECUALI huruf di `keep` yang merupakan huruf khas bahasa itu
       (mis. "é" untuk Sunda, "éè" untuk Jawa). Huruf ini disembunyikan dulu
       sebagai karakter privat agar tidak ikut diuraikan, lalu dikembalikan.
    4. Angka dieja per digit dalam bahasa target (2023 -> dua nol dua tiga).
    5. Selain a-z, huruf `keep`, spasi, dan baris baru diganti spasi.
       Aksara lain (aksara Jawa, Sunda, Arab) ikut terbuang, seperti makalah.
    6. Spasi berurutan diringkas, baris kosong diringkas.
    """
    for m in WIKI40B_MARKERS:
        text = text.replace(m, "\n")
    text = unicodedata.normalize("NFC", text).lower()
    hidden = {c: chr(0xE000 + i) for i, c in enumerate(keep)}
    for c, h in hidden.items():
        text = text.replace(c, h)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    for c, h in hidden.items():
        text = text.replace(h, c)
    for d, w in digits.items():
        text = text.replace(d, f" {w} ")
    text = re.sub(f"[^a-z{re.escape(keep)}\n]+", " ", text)
    text = re.sub(r" +", " ", text)
    text = re.sub(r"( *\n+ *)+", "\n", text)
    return text.strip()


def encode(text: str, alphabet: str = ALPHABET) -> np.ndarray:
    """Teks menjadi id uint8. Lewat UTF-32 agar huruf non-ASCII (é, è) ikut tertangani."""
    codes = np.frombuffer(text.encode("utf-32-le"), dtype=np.uint32)
    size = max(ord(c) for c in alphabet) + 1
    lut = np.full(size, 255, dtype=np.uint8)
    for i, c in enumerate(alphabet):
        lut[ord(c)] = i
    if codes.size and codes.max() >= size:
        raise ValueError("Teks mengandung karakter di luar alfabet. Jalankan cleaner dulu.")
    arr = lut[codes]
    if (arr == 255).any():
        raise ValueError("Teks mengandung karakter di luar alfabet. Jalankan cleaner dulu.")
    return arr


def decode(ids, alphabet: str = ALPHABET) -> str:
    lut = np.array(list(alphabet))
    return "".join(lut[np.asarray(ids, dtype=np.int64)])


# --------------------------------------------------------------------- batas gold

def whitespace_boundaries(x: torch.Tensor) -> torch.Tensor:
    """Batas SETELAH spasi atau baris baru: karakter spasi menutup segmennya."""
    return ((x == SPACE_ID) | (x == NEWLINE_ID)).float()


def fixed_boundaries(x: torch.Tensor, k: int) -> torch.Tensor:
    b = torch.zeros_like(x, dtype=torch.float)
    b[:, ::k] = 1.0
    return b


def unigram_boundaries(text: str, sp) -> np.ndarray:
    """Batas Unigram untuk seluruh aliran teks (Bagian 3.1.2).

    Teks dipecah di spasi dan baris baru dulu, sehingga subword tidak pernah
    melintasi kata. Di dalam kata, batas diletakkan di karakter terakhir setiap
    potongan kecuali potongan terakhir. Potongan terakhir ditutup oleh karakter
    spasi sesudahnya, sama seperti metode whitespace.

    Contoh dengan potongan `pen·ukar·an`:
        teks : p e n u k a r a n _
        b    : 0 0 1 0 0 0 1 0 0 1
    """
    b = np.zeros(len(text), dtype=np.uint8)
    cache: dict[str, list[int]] = {}
    for m in re.finditer(r"[^ \n]+|[ \n]", text):
        tok = m.group()
        if tok in (" ", "\n"):
            b[m.start()] = 1
            continue
        offs = cache.get(tok)
        if offs is None:
            pieces = sp.encode(tok, out_type=str)
            lengths = [len(p.lstrip("▁")) for p in pieces]
            lengths = [n for n in lengths if n > 0]
            assert sum(lengths) == len(tok), (tok, pieces)
            offs = list(np.cumsum(lengths)[:-1] - 1)
            cache[tok] = offs
        for o in offs:
            b[m.start() + o] = 1
    return b


# --------------------------------------------------------------------- iterator

class TrainStream:
    """Potongan acak dari aliran karakter, dapat dilanjutkan dari (epoch, batch)."""

    def __init__(self, data: np.ndarray, batch_size: int, tgt_len: int, seed: int,
                 gold: np.ndarray | None = None):
        # Disimpan sebagai uint8 (1 byte per karakter, sekitar 300 MB untuk wiki40b-id)
        # dan baru dikonversi per batch. int64 untuk seluruh aliran akan memakan 2,4 GB.
        self.data = torch.from_numpy(np.array(data, dtype=np.uint8))
        self.gold = None if gold is None else torch.from_numpy(np.array(gold, dtype=np.uint8))
        self.B, self.T, self.seed = batch_size, tgt_len, seed

    def epoch_plan(self, epoch: int):
        rng = np.random.default_rng([self.seed, epoch])
        offset = int(rng.integers(0, self.T))
        n_chunks = (len(self.data) - offset - 1) // self.T
        perm = rng.permutation(n_chunks)
        return offset, perm

    def batches_per_epoch(self) -> int:
        return (len(self.data) - self.T - 1) // self.T // self.B

    def iterate(self, epoch: int, start_batch: int = 0):
        """Hasilkan (batch_idx, x, y, gold_b) mulai dari start_batch."""
        offset, perm = self.epoch_plan(epoch)
        n = len(perm) // self.B
        idx = torch.arange(self.T)
        for i in range(start_batch, n):
            starts = torch.as_tensor(offset + perm[i * self.B:(i + 1) * self.B] * self.T)
            pos = starts[:, None] + idx[None, :]
            x, y = self.data[pos].long(), self.data[pos + 1].long()
            g = None if self.gold is None else self.gold[pos].float()
            yield i, x, y, g


def eval_windows(n: int, total_len: int, tgt_len: int):
    """Jendela evaluasi: (awal, akhir, jumlah posisi yang dinilai di ujung jendela).

    Jendela pertama menilai seluruh total_len posisinya. Jendela berikutnya
    bergeser tgt_len dan hanya menilai tgt_len posisi terakhir, sehingga setiap
    karakter dinilai tepat sekali dengan konteks minimal total_len - tgt_len.
    Sisa di ujung yang kurang dari tgt_len dibuang.
    """
    usable = n - 1                                     # butuh target x[t+1]
    if usable < total_len:
        return [(0, usable, usable)]
    wins = [(0, total_len, total_len)]
    start = tgt_len
    while start + total_len <= usable:
        wins.append((start, start + total_len, tgt_len))
        start += tgt_len
    return wins


def load_split(data_dir: str | Path, split: str) -> np.ndarray:
    return np.load(Path(data_dir) / f"{split}.npy", mmap_mode="r")
