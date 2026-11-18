"""Ringkas semua run di satu folder menjadi tabel BPC, SF, waktu, dan memori.

    python -m dtp.summarize /content/drive/MyDrive/dtp-nusantara/runs --out results/fase_b

Nama folder run diharapkan <dataset>-<varian>-s<seed>, misalnya wiki40b-id-gumbel-s1.
Run dengan nama yang sama kecuali seed digabung (rata-rata dan simpangan baku).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd
import yaml


def collect(root: Path) -> pd.DataFrame:
    rows = []
    for final in sorted(root.glob("*/final.json")):
        run = final.parent
        f = json.loads(final.read_text())
        cfg = yaml.safe_load((run / "config.yaml").read_text())
        m = re.match(r"(.+)-s(\d+)$", run.name)
        rows.append({
            "run": run.name, "group": m.group(1) if m else run.name,
            "seed": cfg["train"]["seed"], "boundary": cfg["model"]["boundary_type"],
            "steps": f["steps"], "params_M": f["params"] / 1e6,
            "val_bpc": f["valid_bpc"], "test_bpc": f["test_bpc"], "test_sf": f["test_sf"],
            "test_bpc_sampled": f.get("test_bpc_sampled"), "test_sf_sampled": f.get("test_sf_sampled"),
            "step_ms": f.get("step_ms_median"), "peak_mem_gb": f.get("peak_mem_gb"),
            "gpu": " + ".join(f.get("gpus", ["tidak tercatat"])),
        })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default="results/fase_b")
    args = ap.parse_args()
    df = collect(Path(args.root))
    if df.empty:
        raise SystemExit("Belum ada final.json")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "runs.csv", index=False, float_format="%.4f")
    agg = df.groupby("group").agg(
        n_seed=("seed", "count"), boundary=("boundary", "first"),
        test_bpc=("test_bpc", "mean"), test_bpc_sd=("test_bpc", "std"),
        test_sf=("test_sf", "mean"), step_ms=("step_ms", "mean"),
        peak_mem_gb=("peak_mem_gb", "max"),
        gpu=("gpu", lambda g: " / ".join(sorted(set(g))))).sort_values("test_bpc")
    agg.to_csv(out / "summary.csv", float_format="%.4f")
    lines = ["| run | seed | BPC uji | SF | ms/langkah | memori puncak (GB) | GPU |",
             "|---|---:|---:|---:|---:|---:|---|"]
    for g, r in agg.iterrows():
        sd = f" ± {r.test_bpc_sd:.3f}" if r.n_seed > 1 else ""
        ms = "-" if pd.isna(r.step_ms) else f"{r.step_ms:.0f}"
        mem = "-" if pd.isna(r.peak_mem_gb) else f"{r.peak_mem_gb:.1f}"
        lines.append(f"| {g} | {r.n_seed} | {r.test_bpc:.3f}{sd} | {r.test_sf:.2f}x | "
                     f"{ms} | {mem} | {r.gpu} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
