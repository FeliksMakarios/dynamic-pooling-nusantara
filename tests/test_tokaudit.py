import numpy as np

from tokaudit.audit import ByteTokenizer, normalize
from tokaudit.report import parity_with_ci


def test_normalize_collapses_whitespace():
    assert normalize("  Horas  bah\tamang ") == "Horas bah amang"


def test_byte_tokenizer_counts_utf8_bytes():
    counts, unk = ByteTokenizer().count(["abc", "é"])
    assert counts == [3, 2]
    assert unk == [0, 0]


def test_parity_is_ratio_of_sums_and_ci_brackets_point():
    m = np.array([[10, 20], [30, 40], [20, 30]], dtype=float)
    point, lo, hi = parity_with_ci(m, ref_idx=0, rng=np.random.default_rng(0))
    assert np.isclose(point[1], 90 / 60)
    assert point[0] == 1.0
    assert lo[1] <= point[1] <= hi[1]
