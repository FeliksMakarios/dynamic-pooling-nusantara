#!/usr/bin/env bash
# Membuat ulang semua file configs/. Ubah di sini, bukan di file YAML-nya.
set -euo pipefail
cd "$(dirname "$0")/.."
mk() {
  local path=$1 data=$2 btype=$3 layers=$4 steps=$5 warm=$6 ev=$7 xmodel=${8:-} xtrain=${9:-}
  {
    echo "# Dibuat oleh scripts/make_configs.sh. Nilai lain memakai DEFAULTS di src/dtp/train.py"
    echo "data_dir: $data"
    echo "model:"
    echo "  boundary_type: $btype"
    echo "  layers: $layers"
    echo "  attn: rel"
    if [ -n "$xmodel" ]; then printf '%s\n' "$xmodel"; fi
    echo "train:"
    echo "  max_step: $steps"
    echo "  warmup_step: $warm"
    echo "  eval_every: $ev"
    if [ -n "$xtrain" ]; then printf '%s\n' "$xtrain"; fi
  } > "$path"
}
mkdir -p configs/text8 configs/wiki40b-id

# Uji kewarasan text8: 5000 langkah, warmup dipendekkan.
T=data/text8
mk configs/text8/vanilla.yaml    $T none       "[12, 0, 0]" 5000 500 1000
mk configs/text8/whitespace.yaml $T whitespace "[2, 8, 2]"  5000 500 1000
mk configs/text8/gumbel.yaml     $T gumbel     "[2, 8, 2]"  5000 500 1000 "  prior: 0.2
  temperature: 0.5"

# Eksplorasi wiki40b-id: 15.000 langkah, 1 seed. Dipangkas dari 30.000 setelah
# Tahap 1 mengukur biaya nyata (lihat docs/02-rencana-dan-anggaran-compute.md).
# grad_accum 2 agar run yang dilanjutkan di L4 (22,5 GB) tidak kehabisan memori.
W=data/wiki40b-id
GA="  grad_accum: 2"
mk configs/wiki40b-id/vanilla.yaml    $W none       "[12, 0, 0]" 15000 1000 5000 "" "$GA"
mk configs/wiki40b-id/fixed.yaml      $W fixed      "[2, 8, 2]"  15000 1000 5000 "" "  fixed_sf: 2
$GA"
# Fixed dengan SF 5, setara SF Gumbel (4,95), untuk membandingkan pada SF yang sama
# seperti Gambar 3 makalah. Nama varian "fixed5" agar folder run terpisah dari fixed SF 2.
mk configs/wiki40b-id/fixed5.yaml     $W fixed      "[2, 8, 2]"  15000 1000 5000 "" "  fixed_sf: 5
$GA"
mk configs/wiki40b-id/whitespace.yaml $W whitespace "[2, 8, 2]"  15000 1000 5000 "" "$GA"
mk configs/wiki40b-id/unigram.yaml    $W unigram    "[2, 8, 2]"  15000 1000 5000 "" "  unigram_gold: unigram-5000
$GA"
mk configs/wiki40b-id/entropy.yaml    $W entropy    "[2, 8, 2]"  15000 1000 5000 "  entropy_window: 2" "$GA"
mk configs/wiki40b-id/gumbel.yaml     $W gumbel     "[2, 8, 2]"  15000 1000 5000 "  prior: 0.2
  temperature: 0.5" "$GA"
# Fase D: Wikipedia bahasa daerah, model terpisah per bahasa seperti desain makalah.
# Korpus jauh lebih kecil dari wiki40b-id (Jawa 62,6 juta, Sunda 38,7 juta karakter),
# jadi 5.000 langkah (82 juta karakter: 1,3 epoch Jawa, 2,1 epoch Sunda).
# V Unigram dan alpha Gumbel sama dengan bahasa Indonesia agar SF antarbahasa sebanding.
for L in jv su; do
  D=data/wiki-$L
  mkdir -p configs/wiki-$L
  mk configs/wiki-$L/vanilla.yaml    $D none       "[12, 0, 0]" 5000 500 2500 "" "$GA"
  mk configs/wiki-$L/fixed.yaml      $D fixed      "[2, 8, 2]"  5000 500 2500 "" "  fixed_sf: 2
$GA"
  mk configs/wiki-$L/whitespace.yaml $D whitespace "[2, 8, 2]"  5000 500 2500 "" "$GA"
  mk configs/wiki-$L/unigram.yaml    $D unigram    "[2, 8, 2]"  5000 500 2500 "" "  unigram_gold: unigram-5000
$GA"
  mk configs/wiki-$L/entropy.yaml    $D entropy    "[2, 8, 2]"  5000 500 2500 "  entropy_window: 2" "$GA"
  mk configs/wiki-$L/gumbel.yaml     $D gumbel     "[2, 8, 2]"  5000 500 2500 "  prior: 0.2
  temperature: 0.5" "$GA"
done
# Kontrol Fase D: bahasa Indonesia dengan jadwal yang sama persis dengan wiki-jv dan wiki-su
# (5.000 langkah, warmup 500), untuk memisahkan efek bahasa dari efek panjang latih.
# Datanya memakai data/wiki40b-id (lihat DATA_ALIAS di src/dtp/antrean.py).
K=data/wiki40b-id
mkdir -p configs/wiki40b-id-5k
mk configs/wiki40b-id-5k/vanilla.yaml    $K none       "[12, 0, 0]" 5000 500 2500 "" "$GA"
mk configs/wiki40b-id-5k/fixed.yaml      $K fixed      "[2, 8, 2]"  5000 500 2500 "" "  fixed_sf: 2
$GA"
mk configs/wiki40b-id-5k/whitespace.yaml $K whitespace "[2, 8, 2]"  5000 500 2500 "" "$GA"
mk configs/wiki40b-id-5k/unigram.yaml    $K unigram    "[2, 8, 2]"  5000 500 2500 "" "  unigram_gold: unigram-5000
$GA"
mk configs/wiki40b-id-5k/entropy.yaml    $K entropy    "[2, 8, 2]"  5000 500 2500 "  entropy_window: 2" "$GA"
mk configs/wiki40b-id-5k/gumbel.yaml     $K gumbel     "[2, 8, 2]"  5000 500 2500 "  prior: 0.2
  temperature: 0.5" "$GA"
echo "configs dibuat"
