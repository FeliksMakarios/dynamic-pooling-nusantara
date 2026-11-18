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

# Eksplorasi wiki40b-id: 30.000 langkah, 1 seed.
W=data/wiki40b-id
mk configs/wiki40b-id/vanilla.yaml    $W none       "[12, 0, 0]" 30000 2000 5000
mk configs/wiki40b-id/fixed.yaml      $W fixed      "[2, 8, 2]"  30000 2000 5000 "" "  fixed_sf: 2"
mk configs/wiki40b-id/whitespace.yaml $W whitespace "[2, 8, 2]"  30000 2000 5000
mk configs/wiki40b-id/unigram.yaml    $W unigram    "[2, 8, 2]"  30000 2000 5000 "" "  unigram_gold: unigram-5000"
mk configs/wiki40b-id/entropy.yaml    $W entropy    "[2, 8, 2]"  30000 2000 5000 "  entropy_window: 2"
mk configs/wiki40b-id/gumbel.yaml     $W gumbel     "[2, 8, 2]"  30000 2000 5000 "  prior: 0.2
  temperature: 0.5"
echo "configs dibuat"
