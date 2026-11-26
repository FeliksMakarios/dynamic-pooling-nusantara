"""Daftar tokenizer yang diaudit pada Fase A.

Setiap entri dipatok ke commit (revision) HuggingFace tertentu agar angka di
results/fase_a/ dapat direproduksi persis. Repo resmi Meta untuk Llama 3 bersifat
gated, jadi dipakai mirror tanpa gating dari Unsloth. Tokenizer Llama 3.0, 3.1,
dan 3.2 identik (tiktoken BPE, 128.000 token reguler + 256 token spesial).
Bila Anda punya akses ke meta-llama/Meta-Llama-3-8B, jalankan
`python -m tokaudit.audit --verify-llama` di Colab untuk membandingkan hasilnya.

Kami hanya MEMAKAI tokenizer ini untuk menghitung token. Tidak ada file
tokenizer yang disalin ke repo ini, sehingga lisensi model (Llama, Gemma) tidak
memengaruhi lisensi repo.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TokSpec:
    key: str           # nama pendek untuk tabel dan grafik
    label: str         # nama tampilan
    hf_id: str | None  # None berarti tokenizer buatan sendiri (byte-level)
    revision: str | None
    algo: str          # algoritma tokenisasi
    license: str       # lisensi repo model sumber tokenizer
    note: str = ""


TOKENIZERS: tuple[TokSpec, ...] = (
    TokSpec("gpt2", "GPT-2", "openai-community/gpt2",
            "607a30d783dfa663caf39e06633721c8d4cfcd7e",
            "byte-level BPE, 50k", "MIT",
            "Dilatih hampir hanya pada teks Inggris (WebText). Titik acuan terburuk."),
    TokSpec("llama3", "Llama 3", "unsloth/Llama-3.2-1B",
            "9535bd9b1d1dea6acafbdc4813b728796aeb28da",
            "byte-level BPE (tiktoken), 128k", "Llama 3.2 Community License",
            "Mirror Unsloth dari repo resmi yang gated. Tokenizer sama untuk Llama 3.x."),
    TokSpec("gemma3", "Gemma 3", "unsloth/gemma-3-1b-pt",
            "34a98bf3eaecc08c699516f625eb5e56e4c5d99d",
            "SentencePiece BPE, 262k", "Gemma Terms of Use",
            "Mirror Unsloth dari google/gemma-3-1b-pt yang gated."),
    TokSpec("gemma4", "Gemma 4", "google/gemma-4-e2b",
            "433813a669639fd7eaa83155828e9000ed357d53",
            "SentencePiece BPE, 262k", "Apache-2.0",
            "Repo resmi Google, tidak gated."),
    TokSpec("qwen3", "Qwen3", "Qwen/Qwen3-0.6B",
            "c1899de289a04d12100db370d81485cdf75e47ca",
            "byte-level BPE, 151k", "Apache-2.0",
            "Tokenizer yang sama dengan Qwen2.5."),
    TokSpec("qwen3.5", "Qwen3.5", "Qwen/Qwen3.5-0.8B",
            "2fc06364715b967f1860aea9cf38778875588b17",
            "byte-level BPE, 248k", "Apache-2.0",
            "Generasi Qwen dengan kosakata yang diperbesar."),
    TokSpec("xlmr", "XLM-R", "FacebookAI/xlm-roberta-base",
            "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089",
            "SentencePiece Unigram, 250k", "MIT",
            "Dilatih pada CC-100 (100 bahasa, termasuk id, jv, su)."),
    TokSpec("mmbert", "mmBERT", "jhu-clsp/mmBERT-base",
            "c5955035435e2bf121cde7f3c8863ef52ff35d82",
            "SentencePiece BPE, 256k", "MIT",
            "Encoder 1800+ bahasa. Memakai ulang tokenizer Gemma 2."),
    TokSpec("bytes", "UTF-8 bytes", None, None,
            "byte-level, 256", "-",
            "Satu token per byte UTF-8. Mengukur panjang teks itu sendiri."),
)

BY_KEY = {t.key: t for t in TOKENIZERS}

# Kode ISO 639-3 untuk kolom NusaX-MT, urutan tampilan di tabel.
LANGS: dict[str, str] = {
    "english": "eng",
    "indonesian": "ind",
    "javanese": "jav",
    "sundanese": "sun",
    "minangkabau": "min",
    "banjarese": "bjn",
    "madurese": "mad",
    "balinese": "ban",
    "acehnese": "ace",
    "buginese": "bug",
    "ngaju": "nij",
    "toba_batak": "bbc",
}
LANG_NAMES: dict[str, str] = {
    "eng": "Inggris", "ind": "Indonesia", "jav": "Jawa", "sun": "Sunda",
    "min": "Minang", "bjn": "Banjar", "mad": "Madura", "ban": "Bali",
    "ace": "Aceh", "bug": "Bugis", "nij": "Ngaju", "bbc": "Batak Toba",
}
# Nama bahasa dalam bahasa Inggris, untuk grafik di README.md.
LANG_NAMES_EN: dict[str, str] = {
    "eng": "English", "ind": "Indonesian", "jav": "Javanese", "sun": "Sundanese",
    "min": "Minang", "bjn": "Banjarese", "mad": "Madurese", "ban": "Balinese",
    "ace": "Acehnese", "bug": "Buginese", "nij": "Ngaju", "bbc": "Toba Batak",
}
