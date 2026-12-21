#!/bin/bash
# Reproduce the seven benchmark files of the contribution qwen3vl8b_forward_simulation_refinement_v2.
# Usage: bash reproduce_v2.sh PATH_OF_A_JARVIS_LEADERBOARD_CHECKOUT [OUTPUT_FOLDER]
# Needs one GPU (the 4-bit model with a batch of 16 pictures used less than 24 GB) and about 16 CPU cores for the
# forward simulation. The fine-tuned adapter is downloaded from release v2.0 of this repository; train_v2.sh trains it.
# On one NVIDIA GB10 the run takes about 40 minutes.
# Set STEM_SKIP_INSTALL=1 when the packages of requirements.txt are already installed.
set -euo pipefail
LEADERBOARD=$(realpath "$1")
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${2:-$HERE/out/qwen3vl8b_forward_simulation_refinement_v2}
# The submitted files are the answers after one correction, from the run with the default seed 0 of refine.py for the
# sampled first structures.
ROUNDS=${STEM_ROUNDS:-1}
SEED=${STEM_SEED:-0}
cd "$HERE"
if [ "${STEM_SKIP_INSTALL:-0}" != 1 ]; then pip install -r requirements.txt; fi
if [ ! -d atomgpt ]; then git clone -b experiment-3-vision https://github.com/atomgptlab/atomgpt.git atomgpt; fi
git -C atomgpt checkout 518b066c18063d53281c111f4de18ee9b8ae5b9b
export PYTHONPATH=$HERE/atomgpt:$HERE/challenge${PYTHONPATH:+:$PYTHONPATH}
# The training labels are read for one purpose only: the longest label sets the maximum length of a generated answer.
python challenge/prepare_train.py
python challenge/prepare_test.py
ADAPTER=${STEM_ADAPTER:-$HERE/data/adapter_v2}
if [ -z "${STEM_ADAPTER:-}" ]; then
  mkdir -p "$ADAPTER"
  for FILE in adapter_config.json adapter_model.safetensors; do
    if [ ! -s "$ADAPTER/$FILE" ]; then
      curl -L --fail -o "$ADAPTER/$FILE" https://github.com/crhysc/microscopygpt-stem-refinement/releases/download/v2.0/$FILE
    fi
  done
fi
# STEM_MEASURED_LATTICE=1: the report of the forward modeling tool also gives the lattice that the tool measures from the
# image alone, with the other cells that describe that lattice. STEM_MEASURED_FIRST=0: this measurement is not part of
# the input from which the model writes its first structure (the picture and the chemical formula only).
export STEM_MEASURED_LATTICE=1 STEM_MEASURED_FIRST=0
# Deterministic GPU algorithms and a fixed batch size: without them two runs of the same generation give different
# texts for many records, because the GPU libraries may choose among algorithms that round differently.
export STEM_DETERMINISTIC=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
python challenge/refine.py --adapter "$ADAPTER" --out_dir out/refine_test_v2 --split test --batch_size 16 --processes 16 \
  --restart_threshold 0.93 --samples 8 --temperature 0.7 --top_p 0.95 --second_samples 8 --second_temperature 1.0 \
  --accept_margin 0.01 --max_corrections $ROUNDS --seed $SEED
STEM_BENCHMARK_DIR=$LEADERBOARD/jarvis_leaderboard/benchmarks/AI/AtomGen python challenge/make_submission.py out/refine_test_v2/round_$ROUNDS.jsonl "$OUT"
