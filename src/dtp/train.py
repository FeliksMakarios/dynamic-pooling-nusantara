"""Loop pelatihan dengan checkpoint yang tahan sesi Colab terputus.

Pemakaian:
    python -m dtp.train --config configs/text8/whitespace.yaml \
        --out /content/drive/MyDrive/dtp-runs/text8-whitespace-s1 --seed 1

Bila <out>/ckpt.pt sudah ada, pelatihan dilanjutkan dari sana: bobot, optimizer,
langkah, posisi data (epoch dan batch), dan status RNG ikut dipulihkan.
Override nilai config: --set train.max_step=3000 model.prior=0.25

Isi <out>:
    config.yaml   config final yang dipakai
    ckpt.pt       checkpoint terbaru (ditulis atomik: tmp lalu rename)
    log.jsonl     satu baris per log latih dan per evaluasi
    final.json    BPC valid/test, SF, waktu per langkah, memori puncak
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from dtp.data import (SPACE_ID, TrainStream, fixed_boundaries, load_alphabet, load_split,
                      whitespace_boundaries)
from dtp.evaluate import autoregressive_leak, evaluate
from dtp.model import HourglassLM, ModelConfig

DEFAULTS = {
    "data_dir": "data/text8",
    "model": {},
    "train": {
        "max_step": 200_000, "batch_size": 8, "tgt_len": 2048, "lr": 2.5e-4,
        "warmup_step": 4000, "clip": 0.25, "weight_decay": 0.0,
        "adam_b1": 0.9, "adam_b2": 0.999, "adam_eps": 1e-8,
        "amp": "bf16", "seed": 1, "log_every": 100, "eval_every": 5000,
        "eval_max_windows": 500, "ckpt_every_min": 10, "fixed_sf": 2,
        "grad_accum": 1,               # naikkan ke 2 atau 4 bila memori GPU tidak cukup
        "unigram_gold": None,          # mis. "unigram-5000" -> <data_dir>/unigram-5000.train.npy
    },
    "eval": {"total_len": 2048, "tgt_len": 512, "batch_size": 16},
}


# --------------------------------------------------------------------- config

def deep_update(base: dict, new: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (new or {}).items():
        out[k] = deep_update(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str, overrides: list[str]) -> dict:
    cfg = deep_update(DEFAULTS, yaml.safe_load(Path(path).read_text()))
    for item in overrides or []:
        key, val = item.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(val)
    return cfg


# --------------------------------------------------------------------- util

def now_iso() -> str:
    """Waktu sekarang dalam UTC, format ISO 8601 (mis. 2026-11-21T07:39:29Z)."""
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def durasi(train_recs: list[dict], eval_seconds: float, log_every: int) -> dict:
    """Ringkasan waktu untuk final.json.

    train_seconds: waktu latih murni, jumlah step_ms setiap catatan dikali log_every.
    Tidak termasuk evaluasi tengah latih, checkpoint, dan jeda saat sesi putus.
    first_log/last_log: waktu dinding catatan latih pertama dan terakhir (bila tercatat).
    """
    out = {"train_seconds": sum(r["step_ms"] for r in train_recs) * log_every / 1000,
           "final_eval_seconds": eval_seconds}
    times = [r["time"] for r in train_recs if "time" in r]
    if times:
        out["first_log"], out["last_log"] = times[0], times[-1]
    return out


def open_log(path: Path, resume_step: int):
    """Buka log.jsonl tanpa mencatat langkah yang sama dua kali.

    Mulai dari awal (tanpa checkpoint): log lama dari sesi yang terputus sebelum checkpoint
    pertama dihapus. Lanjut dari checkpoint di langkah s: baris yang ditulis setelah s oleh
    sesi yang terputus dibuang, karena langkah itu akan dilatih dan dicatat ulang.
    """
    keep = []
    if resume_step and path.exists():
        keep = [l for l in path.read_text().splitlines()
                if l.strip() and json.loads(l).get("step", 0) <= resume_step]
    path.write_text("".join(l + "\n" for l in keep))
    return path.open("a")


def lr_at(step: int, tc: dict) -> float:
    """Warmup linear lalu satu siklus cosine ke nol (Lampiran B)."""
    if step < tc["warmup_step"]:
        return tc["lr"] * step / tc["warmup_step"]
    progress = (step - tc["warmup_step"]) / max(1, tc["max_step"] - tc["warmup_step"])
    return tc["lr"] * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def rng_state() -> dict:
    s = {"torch": torch.get_rng_state(), "python": random.getstate(),
         "numpy": np.random.get_state()}
    if torch.cuda.is_available():
        s["cuda"] = torch.cuda.get_rng_state_all()
    return s


def set_rng_state(s: dict) -> None:
    torch.set_rng_state(s["torch"])
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    if "cuda" in s and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


def save_atomic(obj, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def gold_batch(model_cfg: ModelConfig, x, g, fixed_sf):
    t = model_cfg.boundary_type
    if t == "whitespace":
        return whitespace_boundaries(x)
    if t == "fixed":
        return fixed_boundaries(x, fixed_sf)
    if t == "unigram":
        return g
    return None


# --------------------------------------------------------------------- utama

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--stop-after", type=int, default=None,
                    help="simulasi sesi terputus: simpan checkpoint lalu keluar setelah N langkah")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ckpt_path = out / "ckpt.pt"
    if (out / "final.json").exists():
        print(f"[train] {out} sudah selesai (final.json ada). Tidak ada yang dijalankan.")
        return
    resume = torch.load(ckpt_path, map_location="cpu", weights_only=False) if ckpt_path.exists() else None

    if resume:
        cfg = resume["config"]
        print(f"[train] lanjut dari langkah {resume['step']}")
    else:
        cfg = load_config(args.config, args.set)
        if args.seed is not None:
            cfg["train"]["seed"] = args.seed
        (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    tc, ec = cfg["train"], cfg["eval"]

    seed = tc["seed"]
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    device = torch.device(args.device)
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, None: None,
                 "none": None}[tc["amp"]]
    if device.type != "cuda":
        amp_dtype = None

    # ---- data
    train = load_split(cfg["data_dir"], "train")
    valid = load_split(cfg["data_dir"], "valid")
    gold = None
    if tc.get("unigram_gold"):
        gold = np.load(Path(cfg["data_dir"]) / f"{tc['unigram_gold']}.train.npy", mmap_mode="r")
    stream = TrainStream(train, tc["batch_size"], tc["tgt_len"], seed, gold)

    # ---- model
    # Ukuran kosakata mengikuti alfabet data (28 untuk text8 dan wiki40b-id,
    # lebih besar untuk bahasa dengan huruf khas seperti é dan è).
    alphabet = load_alphabet(cfg["data_dir"])
    mcfg = ModelConfig(**{"vocab_size": len(alphabet), **cfg["model"], "space_id": SPACE_ID})
    if mcfg.vocab_size < len(alphabet):
        raise SystemExit(f"model.vocab_size {mcfg.vocab_size} lebih kecil dari alfabet data ({len(alphabet)})")
    if mcfg.boundary_type == "unigram":
        assert gold is not None, "boundary_type unigram butuh train.unigram_gold"
    model = HourglassLM(mcfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    print(f"[train] {mcfg.boundary_type} attn={mcfg.attn} params={n_params / 1e6:.1f}M "
          f"device={device} ({gpu})")
    opt = torch.optim.Adam(model.parameters(), lr=tc["lr"], betas=(tc["adam_b1"], tc["adam_b2"]),
                           eps=tc["adam_eps"], weight_decay=tc["weight_decay"])
    scaler = torch.amp.GradScaler(enabled=amp_dtype == torch.float16)

    step, epoch, batch_idx, best_val = 0, 0, 0, float("inf")
    if resume:
        model.load_state_dict(resume["model"])
        opt.load_state_dict(resume["opt"])
        scaler.load_state_dict(resume["scaler"])
        step, epoch, batch_idx = resume["step"], resume["epoch"], resume["batch_idx"]
        best_val = resume["best_val"]
        set_rng_state(resume["rng"])
    else:
        leak = autoregressive_leak(model, mcfg.vocab_size, fixed_sf=tc["fixed_sf"])
        print(f"[train] uji autoregresif: selisih maksimum {leak:.2e}")
        if leak > 1e-4:
            raise SystemExit("Model membocorkan informasi masa depan. Pelatihan dibatalkan.")

    def checkpoint():
        save_atomic({"model": model.state_dict(), "opt": opt.state_dict(),
                     "scaler": scaler.state_dict(), "step": step, "epoch": epoch,
                     "batch_idx": batch_idx, "best_val": best_val, "rng": rng_state(),
                     "config": cfg}, ckpt_path)

    log = open_log(out / "log.jsonl", resume["step"] if resume else 0)
    model.train()
    last_ckpt = time.time()
    window = {"t": 0.0, "n": 0, "stats": {}}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    while step < tc["max_step"]:
        for batch_idx, x, y, g in stream.iterate(epoch, batch_idx):
            if step >= tc["max_step"]:
                break
            t0 = time.perf_counter()
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            gb = gold_batch(mcfg, x, None if g is None else g.to(device), tc["fixed_sf"])
            for pg in opt.param_groups:
                pg["lr"] = lr_at(step, tc)
            # Gradient accumulation: batch dipecah menjadi grad_accum potongan sama besar.
            # Semua loss berupa rata-rata, jadi hasilnya setara dengan satu batch penuh.
            n_acc = tc["grad_accum"]
            opt.zero_grad(set_to_none=True)
            stats = {}
            for xc, yc, gc in zip(x.chunk(n_acc), y.chunk(n_acc),
                                  gb.chunk(n_acc) if gb is not None else [None] * n_acc):
                with torch.autocast(device_type=device.type, dtype=amp_dtype or torch.float32,
                                    enabled=amp_dtype is not None):
                    res = model(xc, yc, gc)
                scaler.scale(res["loss"] / n_acc).backward()
                for k, v in res["stats"].items():
                    stats[k] = stats.get(k, 0.0) + v / n_acc
            res["stats"] = stats
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc["clip"])
            scaler.step(opt)
            scaler.update()
            if device.type == "cuda":
                torch.cuda.synchronize()
            step += 1
            batch_idx += 1                         # batch berikutnya bila resume

            window["t"] += time.perf_counter() - t0
            window["n"] += 1
            for k, v in res["stats"].items():
                window["stats"][k] = window["stats"].get(k, 0.0) + v

            if step % tc["log_every"] == 0:
                n = window["n"]
                rec = {"type": "train", "step": step, "epoch": epoch, "lr": lr_at(step, tc),
                       "gpu": gpu, "time": now_iso(),
                       **{k: v / n for k, v in window["stats"].items()},
                       "step_ms": 1000 * window["t"] / n,
                       "chars_per_s": n * x.numel() / window["t"]}
                rec["bpc"] = rec["lm_loss"] / math.log(2)
                if device.type == "cuda":
                    rec["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 2**30
                log.write(json.dumps(rec) + "\n")
                log.flush()
                print(f"[{step}] bpc {rec['bpc']:.3f} sf {rec.get('sf', 1):.2f} "
                      f"{rec['step_ms']:.0f} ms/langkah")
                window = {"t": 0.0, "n": 0, "stats": {}}

            if step % tc["eval_every"] == 0 or step == tc["max_step"]:
                ev = evaluate(model, valid, max_windows=tc["eval_max_windows"],
                              fixed_sf=tc["fixed_sf"], amp_dtype=amp_dtype, **ec)
                best_val = min(best_val, ev["bpc"])
                log.write(json.dumps({"type": "eval", "step": step, "val_bpc": ev["bpc"],
                                      "val_sf": ev["sf"], "time": now_iso()}) + "\n")
                log.flush()
                print(f"[{step}] VALID bpc {ev['bpc']:.4f} sf {ev['sf']:.2f}")

            if args.stop_after and step >= args.stop_after:
                checkpoint()
                raise SystemExit(f"[train] berhenti paksa di langkah {step} (simulasi)")
            if time.time() - last_ckpt > 60 * tc["ckpt_every_min"]:
                checkpoint()
                last_ckpt = time.time()
        else:
            epoch += 1
            batch_idx = 0
    checkpoint()

    # ---- evaluasi akhir lengkap
    final = {"params": n_params, "steps": step}
    t_eval = time.time()
    for split in ("valid", "test"):
        data = load_split(cfg["data_dir"], split)
        ev = evaluate(model, data, fixed_sf=tc["fixed_sf"], amp_dtype=amp_dtype, **ec)
        final[f"{split}_bpc"], final[f"{split}_sf"] = ev["bpc"], ev["sf"]
        if mcfg.boundary_type == "gumbel":
            model.cfg.gumbel_eval = "sample"
            ev = evaluate(model, data, fixed_sf=tc["fixed_sf"], amp_dtype=amp_dtype, **ec)
            final[f"{split}_bpc_sampled"], final[f"{split}_sf_sampled"] = ev["bpc"], ev["sf"]
            model.cfg.gumbel_eval = "threshold"
    recs = [json.loads(l) for l in (out / "log.jsonl").read_text().splitlines()]
    tr = [r for r in recs if r["type"] == "train"]
    if tr:
        final["step_ms_median"] = float(np.median([r["step_ms"] for r in tr]))
        # Run yang dilanjutkan setelah sesi putus bisa berpindah GPU (mis. L4 lalu A100).
        by_gpu: dict[str, list[float]] = {}
        for r in tr:
            by_gpu.setdefault(r.get("gpu", "tidak tercatat"), []).append(r["step_ms"])
        final["gpus"] = sorted(by_gpu)
        final["step_ms_by_gpu"] = {g: float(np.median(v)) for g, v in by_gpu.items()}
        final["peak_mem_gb"] = max(r.get("peak_mem_gb", 0.0) for r in tr)
        final.update(durasi(tr, eval_seconds=time.time() - t_eval, log_every=tc["log_every"]))
    (out / "final.json").write_text(json.dumps(final, indent=2))
    print(json.dumps(final, indent=2))


if __name__ == "__main__":
    main()
