import math
from pathlib import Path

import numpy as np
import pytest
import torch

from dtp.boundary import binomial_prior_loss, entropy_spike_targets, gumbel_sigmoid
from dtp.data import (ALPHABET, TrainStream, clean_text8_style, DIGITS_ID, encode,
                      eval_windows, unigram_boundaries)
from dtp.evaluate import autoregressive_leak, evaluate
from dtp.model import HourglassLM, ModelConfig
from dtp.pooling import downsample, shortening_factor, upsample


# ------------------------------------------------------------------ pooling

def test_downsample_averages_closed_segments_and_drops_open_tail():
    # 6 karakter, batas di t=1 dan t=3: segmen [0,1], [2,3], sisa [4,5] belum ditutup.
    h = torch.arange(6, dtype=torch.float).view(1, 6, 1)
    b = torch.tensor([[0, 1, 0, 1, 0, 0]], dtype=torch.float)
    null = torch.tensor([-1.0])
    s = downsample(h, b, null)
    assert s.shape == (1, 3, 1)
    assert s.squeeze().tolist() == [-1.0, 0.5, 2.5]


def test_upsample_gives_each_char_only_finished_segments():
    s = torch.tensor([[[-1.0], [10.0], [20.0]]])                  # null, seg1, seg2
    b = torch.tensor([[0, 1, 0, 1, 0, 0]], dtype=torch.float)
    u = upsample(s, b).squeeze().tolist()
    # t=0 belum ada segmen selesai -> null. t=1 menutup seg1 -> seg1 sendiri.
    # t=2 di tengah seg2 -> seg1. t=3 menutup seg2 -> seg2. t=4,5 -> seg2.
    assert u == [-1.0, 10.0, 10.0, 20.0, 20.0, 20.0]


def test_pooling_passes_gradient_to_boundaries():
    h = torch.randn(1, 6, 4)
    b = torch.tensor([[0, 1, 0, 1, 0, 0]], dtype=torch.float, requires_grad=True)
    s = downsample(h, b, torch.zeros(4))
    upsample(s, b).pow(2).sum().backward()
    assert b.grad is not None and b.grad.abs().sum() > 0


def test_no_boundaries_returns_only_null_group():
    h = torch.randn(2, 5, 3)
    s = downsample(h, torch.zeros(2, 5), torch.ones(3))
    assert s.shape == (2, 1, 3)
    assert torch.equal(upsample(s, torch.zeros(2, 5)), torch.ones(2, 5, 3))


def test_shortening_factor():
    b = torch.tensor([[0, 1, 0, 1, 0, 0]], dtype=torch.float)
    assert shortening_factor(b) == 6 / 3


# ------------------------------------------------------------------ boundary

def test_gumbel_hard_values_are_binary_with_soft_gradient():
    logits = torch.zeros(4, 50, requires_grad=True)
    soft, hard = gumbel_sigmoid(logits, temperature=0.5)
    assert set(hard.unique().tolist()) <= {0.0, 1.0}
    hard.sum().backward()
    assert logits.grad.abs().sum() > 0


def test_binomial_prior_is_minimised_near_alpha():
    L, alpha = 100, 0.2
    losses = {k: binomial_prior_loss(torch.cat([torch.ones(1, k), torch.zeros(1, L - k)], 1), alpha).item()
              for k in (5, 20, 50)}
    assert losses[20] < losses[5] and losses[20] < losses[50]


def test_entropy_spikes_window():
    # Entropi tinggi di posisi 2 dan 5 (logit datar), rendah di tempat lain.
    logits = torch.full((1, 7, 4), -10.0)
    logits[..., 0] = 10.0
    logits[0, 2] = 0.0
    logits[0, 5] = 0.0
    spikes = entropy_spike_targets(logits, window=2)[0].tolist()
    assert spikes[2] == 1.0 and spikes[5] == 1.0
    assert spikes[3] == 0.0 and spikes[4] == 0.0 and spikes[6] == 0.0


# ------------------------------------------------------------------ data

def test_cleaner_indonesian():
    raw = "\n_START_ARTICLE_\nKafé  Jakarta\n_START_PARAGRAPH_\nDibuka 2023, harganya Rp50.000!"
    out = clean_text8_style(raw, DIGITS_ID)
    assert out == ("kafe jakarta\ndibuka dua nol dua tiga harganya rp lima nol nol nol nol")
    assert set(out) <= set(ALPHABET)


class FakeSP:
    def __init__(self, table):
        self.table = table

    def encode(self, word, out_type=str):
        return self.table[word]


def test_unigram_boundaries_close_pieces_and_words():
    sp = FakeSP({"penukaran": ["▁pen", "ukar", "an"], "uang": ["▁uang"]})
    b = unigram_boundaries("penukaran uang", sp).tolist()
    #       p e n u k a r a n _ u a n g
    assert b == [0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0]


def test_train_stream_is_deterministic_and_resumable():
    data = encode("abc def ghi " * 200)
    s = TrainStream(data, batch_size=2, tgt_len=16, seed=7)
    full = [(i, x) for i, x, _, _ in s.iterate(epoch=0)]
    resumed = [(i, x) for i, x, _, _ in s.iterate(epoch=0, start_batch=3)]
    assert full[3][0] == resumed[0][0] and torch.equal(full[3][1], resumed[0][1])
    _, x, y, _ = next(s.iterate(epoch=0))
    assert torch.equal(x[:, 1:], y[:, :-1])


def test_eval_windows_score_each_char_once():
    wins = eval_windows(n=5000, total_len=2048, tgt_len=512)
    scored = sum(k for _, _, k in wins)
    assert scored == 2048 + 512 * (len(wins) - 1)
    assert all(e - s == 2048 for s, e, _ in wins)


# ------------------------------------------------------------------ model

def tiny(boundary_type, **kw):
    layers = (4, 0, 0) if boundary_type == "none" else (1, 2, 1)
    cfg = ModelConfig(vocab_size=len(ALPHABET), d_model=32, n_head=2, d_head=16, d_inner=64,
                      layers=layers, boundary_type=boundary_type, dropout=0.0, dropatt=0.0, **kw)
    torch.manual_seed(0)
    return HourglassLM(cfg)


@pytest.mark.parametrize("btype", ["none", "fixed", "whitespace", "unigram", "entropy", "gumbel"])
@pytest.mark.parametrize("attn", ["rel", "rope"])
def test_no_future_leak(btype, attn):
    model = tiny(btype, attn=attn)
    if btype in ("unigram", "entropy", "gumbel"):
        # Geser bias predictor agar sebagian posisi benar-benar menjadi batas.
        torch.nn.init.normal_(model.bp.mlp[2].weight, 0, 1.0)
    assert autoregressive_leak(model, len(ALPHABET)) < 1e-5


@pytest.mark.parametrize("btype", ["none", "fixed", "whitespace", "unigram", "entropy", "gumbel"])
def test_forward_backward_all_variants(btype):
    model = tiny(btype)
    model.train()
    x = torch.randint(0, len(ALPHABET), (2, 40))
    x[:, ::4] = 0
    y = torch.roll(x, -1, 1)
    gold = None
    if btype == "whitespace":
        gold = (x == 0).float()
    elif btype == "fixed":
        gold = torch.zeros_like(x, dtype=torch.float)
        gold[:, ::2] = 1
    elif btype == "unigram":
        gold = (torch.rand(2, 40) < 0.3).float()
    res = model(x, y, gold)
    res["loss"].backward()
    assert math.isfinite(res["loss"].item())
    if btype in ("unigram", "entropy", "gumbel"):
        assert model.bp.mlp[0].weight.grad.abs().sum() > 0


def test_evaluate_runs_on_cpu():
    model = tiny("whitespace")
    data = encode("horas bah amang " * 100)
    ev = evaluate(model, data, total_len=64, tgt_len=16, batch_size=4, amp_dtype=None)
    assert 0 < ev["bpc"] < 10 and ev["sf"] > 1


# ------------------------------------------------------------------ antrean

def test_parse_run_and_skip_finished(tmp_path):
    from dtp.antrean import Run, parse_run, run_one

    assert parse_run("text8:gumbel:2") == Run("text8", "gumbel", 2)
    assert parse_run("wiki40b-id:unigram:1").name == "wiki40b-id-unigram-s1"
    # fixed5 (fixed SF 5) hanya ada untuk wiki40b-id, dan configs-nya harus memakai SF 5.
    assert parse_run("wiki40b-id:fixed5:2").name == "wiki40b-id-fixed5-s2"
    with pytest.raises(ValueError):
        parse_run("text8:fixed5:1")
    import yaml
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/wiki40b-id/fixed5.yaml").read_text())
    assert cfg["model"]["boundary_type"] == "fixed" and cfg["train"]["fixed_sf"] == 5
    # Run kontrol 5.000 langkah: folder run sendiri, data dipakai ulang dari wiki40b-id.
    from dtp.antrean import data_name
    assert parse_run("wiki40b-id-5k:gumbel:1").name == "wiki40b-id-5k-gumbel-s1"
    assert data_name("wiki40b-id-5k") == "wiki40b-id" and data_name("wiki-jv") == "wiki-jv"
    k = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/wiki40b-id-5k/gumbel.yaml").read_text())
    jv = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/wiki-jv/gumbel.yaml").read_text())
    assert k["train"] == jv["train"] and k["model"] == jv["model"]
    for bad in ("text8:gumbel", "text9:gumbel:1", "text8:bpe:1"):
        with pytest.raises(ValueError):
            parse_run(bad)
    done = tmp_path / "runs" / "text8-vanilla-s1"
    done.mkdir(parents=True)
    (done / "final.json").write_text("{}")
    assert run_one(parse_run("text8:vanilla:1"), tmp_path, tmp_path, tmp_path, []) == "dilewati"


def test_evaluate_shrinks_batch_on_oom():
    model = tiny("whitespace")
    data = encode("horas bah amang " * 100)
    kw = dict(total_len=64, tgt_len=16, amp_dtype=None)
    ref = evaluate(model, data, batch_size=2, **kw)
    real_forward = model.forward

    def flaky_forward(x, *a, **k):
        if x.size(0) > 2:
            raise torch.OutOfMemoryError("simulasi")
        return real_forward(x, *a, **k)

    model.forward = flaky_forward
    got = evaluate(model, data, batch_size=8, **kw)
    assert got["n_scored"] == ref["n_scored"]
    assert abs(got["bpc"] - ref["bpc"]) < 1e-5


def test_boundary_gradient_comes_only_from_downsample():
    # Upsample tidak boleh mengirim gradien ke b (setara normalisasi per baris di kode resmi).
    s = torch.randn(1, 3, 4, requires_grad=True)
    b = torch.tensor([[0, 1, 0, 1, 0, 0]], dtype=torch.float, requires_grad=True)
    upsample(s, b).pow(2).sum().backward()
    assert b.grad is None or b.grad.abs().sum() == 0
    assert s.grad.abs().sum() > 0


# ------------------------------------------------------------------ Fase D: alfabet per bahasa

def test_cleaner_keeps_language_specific_letters():
    from dtp.data import clean_text8_style
    raw = "Désa Kéwan akèh Sangsêkrêta 12 ꦗꦮ Hokkaidō"
    jv = clean_text8_style(raw, {"1": "siji", "2": "loro"}, keep="éè")
    assert jv == "désa kéwan akèh sangsekreta siji loro hokkaido"
    # Tanpa keep, perilaku lama (bahasa Indonesia) tidak berubah.
    assert clean_text8_style("Désa akèh", DIGITS_ID) == "desa akeh"


def test_alphabet_extension_keeps_space_and_newline_ids():
    from dtp.data import NEWLINE_ID, SPACE_ID, decode, make_alphabet
    a = make_alphabet("éè")
    assert a.index(" ") == SPACE_ID and a.index("\n") == NEWLINE_ID
    ids = encode("désa akèh\nx", a)
    assert ids.max() == len(a) - 1 and decode(ids, a) == "désa akèh\nx"
    assert encode("abc").tolist() == [1, 2, 3]          # id lama tidak bergeser
    with pytest.raises(ValueError):
        encode("désa")                                  # é tidak ada di alfabet dasar


def test_load_alphabet_and_unigram_vocab(tmp_path):
    from pathlib import Path
    from dtp.antrean import parse_run, unigram_vocab
    from dtp.data import load_alphabet, make_alphabet
    assert load_alphabet(tmp_path) == ALPHABET
    (tmp_path / "alphabet.txt").write_text(make_alphabet("é"), encoding="utf-8")
    assert load_alphabet(tmp_path).endswith("é")
    repo = Path(__file__).resolve().parents[1]
    assert unigram_vocab(repo, "wiki-jv") == 5000
    assert parse_run("wiki-su:gumbel:1").name == "wiki-su-gumbel-s1"


# ------------------------------------------------------------------ Fase C: analisis batas

def test_segmentasi_imbuhan():
    pytest.importorskip("Sastrawi")
    from dtp.morfologi import segmentasi
    s = segmentasi("dikembalikan")
    assert s.morfem == ["di", "kembali", "kan"] and [sorted(b) for b in s.batas] == [[1], [8]]
    assert s.jenis == ["di-", "-kan"] and not s.peluluhan
    s = segmentasi("memukul")                       # peluluhan: me|mukul atau mem|ukul
    assert s.peluluhan and [sorted(b) for b in s.batas] == [[1, 2]] and s.jenis == ["meN-"]
    assert segmentasi("ke").morfem == ["ke"]        # kata dasar tanpa imbuhan


def test_analyse_categories():
    from dtp.analisis_batas import analyse
    text = "dikembalikan uang"
    gold = [(frozenset({1}), "di-", False), (frozenset({8}), "-kan", False)]
    b = np.zeros(len(text), dtype=np.uint8)
    b[1] = 1      # di|           -> imbuhan
    b[4] = 1      # dikem|        -> dalam kata
    b[11] = 1     # ...kan|       -> akhir kata
    b[12] = 1     # spasi         -> spasi
    m = analyse(text, b, gold)
    assert m["pct_imbuhan"] == m["pct_dalam kata"] == m["pct_akhir kata"] == m["pct_spasi"] == 0.25
    assert m["recall_imbuhan"] == 0.5
    assert m["per_jenis"]["di-"]["recall"] == 1.0 and m["per_jenis"]["-kan"]["recall"] == 0.0


def test_model_boundaries_cover_every_position():
    from dtp.analisis_batas import model_boundaries
    model = tiny("whitespace")
    ids = encode(("horas bah amang di kembalikan " * 40).strip())
    b = model_boundaries(model, ids, total_len=64, stride=48, batch_size=3)
    expected = ((ids == 0) | (ids == len(ALPHABET) - 1)).astype(np.uint8)
    assert np.array_equal(b, expected)


def test_huruf_sebelum_hanya_batas_dalam_kata():
    from dtp.analisis_batas import huruf_sebelum
    text = "satu tiga"
    b = np.zeros(len(text), dtype=np.uint8)
    b[[0, 2, 3, 4, 5]] = 1        # s|at|u| |t|iga: posisi 3 (akhir kata) dan 4 (spasi) tidak dihitung
    assert huruf_sebelum(text, b) == {"s": 1, "t": 2}


def test_open_log_tanpa_langkah_ganda(tmp_path):
    import json as _json
    from dtp.train import open_log
    p = tmp_path / "log.jsonl"
    p.write_text("".join(_json.dumps({"type": "train", "step": s}) + "\n" for s in (100, 200, 300, 400)))
    open_log(p, 200).close()                      # lanjut dari checkpoint langkah 200
    assert [_json.loads(l)["step"] for l in p.read_text().splitlines()] == [100, 200]
    open_log(p, 0).close()                        # mulai ulang tanpa checkpoint
    assert p.read_text() == ""


def test_durasi_dari_log():
    from dtp.train import durasi
    recs = [{"step_ms": 200.0, "time": "2026-11-21T00:00:00Z"}, {"step_ms": 210.0, "time": "2026-11-21T00:00:21Z"}]
    d = durasi(recs, eval_seconds=12.5, log_every=100)
    assert abs(d["train_seconds"] - 41.0) < 1e-9 and d["final_eval_seconds"] == 12.5
    assert d["first_log"] == "2026-11-21T00:00:00Z" and d["last_log"] == "2026-11-21T00:00:21Z"
    assert "first_log" not in durasi([{"step_ms": 1.0}], 0.0, 100)   # log lama tanpa waktu
