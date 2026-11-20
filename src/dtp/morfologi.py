"""Segmentasi imbuhan bahasa Indonesia sebagai acuan batas morfem untuk Fase C.

Penjelasan sederhana ada di docs/05-fase-c-analisis-batas.md bagian 2.

Cara kerja:
1. Kata dasar dicari dengan stemmer Sastrawi (algoritma Nazief-Adriani yang
   dimodifikasi, lisensi MIT, memakai kamus kata dasar).
2. Kata dasar dicari posisinya di dalam kata. Bagian sebelumnya adalah awalan,
   bagian sesudahnya adalah akhiran.
3. Awalan dan akhiran dipecah lagi menjadi imbuhan yang dikenal
   (mis. `memper` = `mem` + `per`, `kannya` = `kan` + `nya`).

Peluluhan: pada `memukul` (meN- + pukul), huruf awal kata dasar luluh menjadi
bunyi sengau. Batas `me|mukul` dan `mem|ukul` sama-sama bisa dibela, jadi
keduanya diterima sebagai satu batas. Kata seperti ini ditandai `peluluhan=True`.

Konvensi posisi sama dengan model: batas di posisi t berarti segmen DITUTUP
setelah karakter t. Batas imbuhan `di|kembali|kan` berada di posisi 1 dan 8.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

PREFIX_1 = ("meng", "meny", "mem", "men", "me", "peng", "peny", "pem", "pen", "pe",
            "ber", "bel", "be", "ter", "te", "per", "di", "ke", "se")
PREFIX_2 = ("per", "ber", "ter", "ke", "pe")
DERIV = ("kan", "an", "i")
POSS = ("nya", "ku", "mu")
PARTICLE = ("lah", "kah", "tah", "pun")
# Bentuk dasar (alomorf disatukan) untuk statistik per imbuhan.
NORMAL = {"me": "meN-", "mem": "meN-", "men": "meN-", "meng": "meN-", "meny": "meN-",
          "pe": "peN-", "pem": "peN-", "pen": "peN-", "peng": "peN-", "peny": "peN-",
          "ber": "ber-", "be": "ber-", "bel": "ber-", "ter": "ter-", "te": "ter-",
          "per": "per-", "di": "di-", "ke": "ke-", "se": "se-"}


@dataclass
class Segmentasi:
    kata: str
    morfem: list[str]
    # Setiap batas adalah himpunan posisi yang diterima (lebih dari satu bila peluluhan).
    batas: list[frozenset[int]] = field(default_factory=list)
    jenis: list[str] = field(default_factory=list)   # nama imbuhan di sisi batas, mis. "di-", "-kan"
    peluluhan: bool = False
    dasar: str = ""


def _split_prefix(p: str) -> list[str] | None:
    if not p:
        return []
    for a in PREFIX_1:
        if p == a:
            return [a]
        if p.startswith(a):
            rest = p[len(a):]
            if rest in PREFIX_2:
                return [a, rest]
    return None


def _split_suffix(s: str) -> list[str] | None:
    if not s:
        return []
    for d in ("",) + DERIV:
        for q in ("",) + POSS:
            for r in ("",) + PARTICLE:
                if d + q + r == s:
                    return [x for x in (d, q, r) if x]
    return None


@lru_cache(maxsize=None)
def _stemmer():
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    return StemmerFactory().create_stemmer()


@lru_cache(maxsize=200_000)
def segmentasi(kata: str) -> Segmentasi | None:
    """Segmentasi satu kata (huruf kecil, a-z). None bila tidak bisa diselaraskan."""
    dasar = _stemmer().stem(kata)
    if not dasar or dasar == kata:
        return Segmentasi(kata, [kata], dasar=kata)
    luluh = False
    i = kata.find(dasar)
    if i < 0 and len(dasar) > 2:
        # Peluluhan: huruf pertama kata dasar hilang (pukul -> mukul, tulis -> nulis).
        j = kata.find(dasar[1:])
        if j > 0 and kata[:j].startswith(("me", "pe")):
            i, luluh = j, True
    if i < 0:
        return None
    awal, akhir = kata[:i], kata[i + len(dasar if not luluh else dasar[1:]):]
    pre, suf = _split_prefix(awal), _split_suffix(akhir)
    if pre is None or suf is None:
        return None
    inti = kata[i:len(kata) - len(akhir)]
    morfem = pre + [inti] + suf
    batas, jenis, pos = [], [], -1
    for k, m in enumerate(morfem[:-1]):
        pos += len(m)
        posisi = {pos}
        if luluh and k == len(pre) - 1:
            posisi.add(pos - (len(m) - 2))          # setelah "me"/"pe" juga diterima
        batas.append(frozenset(posisi))
        jenis.append(NORMAL.get(m, f"{m}-") if k < len(pre) else f"-{morfem[k + 1]}")
    return Segmentasi(kata, morfem, batas, jenis, luluh, dasar)
