"""Jalankan beberapa run berurutan, misalnya seluruh Tahap 1 dalam satu kali Run all.

Setiap run ditulis sebagai "dataset:varian:seed", misalnya "text8:gumbel:1".
Untuk setiap run, modul ini:
1. melewati run yang sudah punya final.json (aman diulang setelah sesi putus),
2. menyiapkan data: salin cache dari Drive, unduh dan bersihkan bila belum ada,
   latih Unigram bila varian unigram, lalu simpan hasilnya kembali ke Drive,
3. menjalankan dtp.train. Run yang terputus di tengah otomatis dilanjutkan
   dari checkpoint di Drive.

Pemakaian (dari folder repo):
    PYTHONPATH=src python -u -m dtp.antrean --drive-root /content/drive/MyDrive/dtp-nusantara \
        --runs text8:vanilla:1 text8:whitespace:1 text8:gumbel:1
"""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

PREP_SCRIPT = {
    "text8": ["scripts/prepare_text8.py"],
    "wiki40b-id": ["scripts/prepare_wiki40b_id.py"],
    "wiki-jv": ["scripts/prepare_wikipedia.py", "--lang", "jv"],   # Fase D
    "wiki-su": ["scripts/prepare_wikipedia.py", "--lang", "su"],   # Fase D
    "wiki40b-id-5k": ["scripts/prepare_wiki40b_id.py"],              # kontrol Fase D
}
# Dataset yang memakai data dataset lain. wiki40b-id-5k adalah run kontrol bahasa Indonesia
# dengan jadwal 5.000 langkah seperti Fase D: datanya sama dengan wiki40b-id (tidak diunduh
# ulang), hanya config dan folder run-nya yang berbeda.
DATA_ALIAS = {"wiki40b-id-5k": "wiki40b-id"}


def data_name(dataset: str) -> str:
    return DATA_ALIAS.get(dataset, dataset)
VARIANTS = ("vanilla", "fixed", "whitespace", "unigram", "entropy", "gumbel")
# Varian tambahan yang hanya ada untuk dataset tertentu: fixed SF 5 (wiki40b-id).
EXTRA_VARIANTS = {"wiki40b-id": ("fixed5",)}
DATA_FILES = ("*.npy", "*.model", "alphabet.txt")


def unigram_vocab(repo: Path, dataset: str) -> int:
    """Ukuran kosakata Unigram dibaca dari configs/<dataset>/unigram.yaml (train.unigram_gold)."""
    import yaml

    cfg = yaml.safe_load((repo / "configs" / dataset / "unigram.yaml").read_text())
    return int(cfg["train"]["unigram_gold"].split("-")[1])


@dataclass(frozen=True)
class Run:
    dataset: str
    variant: str
    seed: int

    @property
    def name(self) -> str:
        return f"{self.dataset}-{self.variant}-s{self.seed}"


def parse_run(spec: str) -> Run:
    parts = spec.split(":")
    if len(parts) != 3:
        raise ValueError(f"'{spec}' harus berbentuk dataset:varian:seed, mis. text8:gumbel:1")
    dataset, variant, seed = parts
    if dataset not in PREP_SCRIPT:
        raise ValueError(f"dataset '{dataset}' tidak dikenal. Pilihan: {list(PREP_SCRIPT)}")
    allowed = VARIANTS + EXTRA_VARIANTS.get(dataset, ())
    if variant not in allowed:
        raise ValueError(f"varian '{variant}' tidak dikenal untuk {dataset}. Pilihan: {list(allowed)}")
    return Run(dataset, variant, int(seed))


def _sh(cmd: list[str], cwd: Path) -> None:
    print("$", " ".join(shlex.quote(c) for c in cmd), flush=True)
    env = {**os.environ, "PYTHONPATH": str(cwd / "src")}
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def _sync(src: Path, dst: Path, patterns: tuple[str, ...]) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for pat in patterns:
        for f in src.glob(pat):
            if not (dst / f.name).exists():
                shutil.copy(f, dst / f.name)


def prepare_data(run: Run, repo: Path, data_local: Path, data_drive: Path) -> None:
    """Data hanya diunduh sekali. Sesi berikutnya cukup menyalin .npy dari Drive."""
    _sync(data_drive, data_local, DATA_FILES)
    if not (data_local / "test.npy").exists():
        _sh([sys.executable, *PREP_SCRIPT[run.dataset], "--out", str(data_local)], repo)
    if run.variant == "unigram":
        vocab = unigram_vocab(repo, run.dataset)
        if not (data_local / f"unigram-{vocab}.train.npy").exists():
            _sh([sys.executable, "scripts/train_unigram.py", "--data", str(data_local),
                 "--vocab", str(vocab)], repo)
    _sync(data_local, data_drive, DATA_FILES)


def run_one(run: Run, repo: Path, drive_root: Path, local_root: Path, extra: list[str]) -> str:
    run_dir = drive_root / "runs" / run.name
    if (run_dir / "final.json").exists():
        print(f"\n=== {run.name}: sudah selesai, dilewati", flush=True)
        return "dilewati"
    print(f"\n=== {run.name}: mulai", flush=True)
    data_local = local_root / data_name(run.dataset)
    prepare_data(run, repo, data_local, drive_root / "data" / data_name(run.dataset))
    _sh([sys.executable, "-u", "-m", "dtp.train",
         "--config", f"configs/{run.dataset}/{run.variant}.yaml",
         "--out", str(run_dir), "--seed", str(run.seed),
         "--set", f"data_dir={data_local}", *extra], repo)
    return "selesai"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="dataset:varian:seed ...")
    ap.add_argument("--drive-root", required=True)
    ap.add_argument("--local-root", default="/content/data")
    ap.add_argument("--extra", default="", help="override untuk semua run, mis. 'train.grad_accum=2'")
    args = ap.parse_args()

    runs = [parse_run(s) for s in args.runs]          # validasi semua dulu sebelum mulai
    repo = Path(__file__).resolve().parents[2]
    status = {}
    for run in runs:
        status[run.name] = run_one(run, repo, Path(args.drive_root), Path(args.local_root),
                                   args.extra.split())
    print("\n=== Antrean selesai")
    for name, st in status.items():
        print(f"  {name}: {st}")


if __name__ == "__main__":
    main()
