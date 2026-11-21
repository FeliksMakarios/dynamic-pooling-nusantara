"""Kumpulkan hasil semua run dari folder runs di Drive ke CSV di results/.

Membaca <runs>/<run>/final.json dan log.jsonl, lalu menulis:
    results/fase_b/runs-wiki40b-id.csv     (wiki40b-id, termasuk fixed5)
    results/fase_d/runs-fase-d.csv         (wiki-jv, wiki-su, wiki40b-id-5k)
    results/kurva-latih/latih.csv.gz, evaluasi.csv   (lewat analyze_kurva --from-logs)

Run yang belum punya final.json dilewati. Setelah ini, jalankan analyze_fase_b.py,
analyze_fase_d.py, analyze_kurva.py, dan catat_durasi.py.

    python scripts/kumpulkan_hasil.py --runs /content/drive/MyDrive/dtp-nusantara/runs
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GPU_LABEL = {"NVIDIA A100-SXM4-40GB": "A100-40GB", "NVIDIA L4": "L4"}
FASE_D = ("wiki-jv", "wiki-su", "wiki40b-id-5k")


def parse(name: str) -> tuple[str, str, int]:
    ds, var, seed = name.rsplit("-", 2)
    return ds, var, int(seed[1:])


def gpu_label(final: dict) -> str:
    gpus = [GPU_LABEL.get(g, g) for g in final.get("gpus", [])]
    return "+".join(gpus) if gpus else "tidak tercatat"


def collect(runs: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    b, d = [], []
    for f in sorted(runs.glob("*/final.json")):
        fin = json.loads(f.read_text())
        ds, var, seed = parse(f.parent.name)
        row = {"variant": var, "seed": seed, "test_bpc": fin["test_bpc"], "valid_bpc": fin["valid_bpc"],
               "test_sf": fin["test_sf"], "step_ms": fin.get("step_ms_median"), "peak_mem_gb": fin.get("peak_mem_gb")}
        if ds == "wiki40b-id":
            b.append({**row, "gpu": gpu_label(fin)})
        elif ds in FASE_D:
            d.append({"dataset": ds, **row})
    return pd.DataFrame(b), pd.DataFrame(d)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True, help="folder runs di Drive")
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    args = ap.parse_args()

    b, d = collect(args.runs)
    if not b.empty:
        b.to_csv(args.results / "fase_b" / "runs-wiki40b-id.csv", index=False)
    if not d.empty:
        d.to_csv(args.results / "fase_d" / "runs-fase-d.csv", index=False)
    print(f"[kumpulkan] wiki40b-id: {len(b)} run, Fase D: {len(d)} run")

    # Log: salin ke folder sementara dengan nama <run>.jsonl, lalu bangun CSV kurva latih.
    with tempfile.TemporaryDirectory() as tmp:
        n = 0
        for f in sorted(args.runs.glob("*/log.jsonl")):
            if (f.parent / "final.json").exists():
                shutil.copy(f, Path(tmp) / f"{f.parent.name}.jsonl")
                n += 1
        subprocess.run([sys.executable, str(ROOT / "scripts" / "analyze_kurva.py"), "--from-logs", tmp],
                       check=True, stdout=subprocess.DEVNULL)
    print(f"[kumpulkan] kurva latih dari {n} log")


if __name__ == "__main__":
    main()
