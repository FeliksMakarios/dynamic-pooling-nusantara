"""Tabel LaTeX di naskah/tmlr/tables harus sama dengan hasil skrip dari results/."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _modul():
    spec = importlib.util.spec_from_file_location("buat_tabel_latex", ROOT / "scripts" / "buat_tabel_latex.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_tabel_sesuai_results():
    m = _modul()
    for name, isi in m.build().items():
        berkas = ROOT / "naskah" / "tmlr" / "tables" / f"{name}.tex"
        assert berkas.read_text() == isi, f"{name}.tex usang, jalankan scripts/buat_tabel_latex.py"


def test_angka_kunci_tabel_utama():
    isi = _modul().table_main()
    # Angka yang dikutip di ringkasan Fase B.
    assert "\\textbf{1.1672} $\\pm$ 0.0007" in isi          # Unigram terbaik
    assert "$-0.0279$ (0.006)$^\\star$" in isi              # Unigram vs fixed SF 5
    assert "$-0.0272$ ($<$0.001)$^\\star$" in isi           # Gumbel vs fixed SF 5
