#!/bin/bash
# Reproduce the seven benchmark files of the contribution qwen3vl8b_forward_simulation_refinement.
# Usage: bash reproduce.sh PATH_OF_A_JARVIS_LEADERBOARD_CHECKOUT [OUTPUT_FOLDER]
# Needs one GPU (the 4-bit model with a batch of 16 pictures used less than 24 GB) and about 16 CPU cores for the
# forward simulation. The fine-tuned adapter is downloaded from the release of this repository; the training
# itself is described in README.md. On one NVIDIA GB10 the run takes about 45 minutes.
set -euo pipefail
LEADERBOARD=$(realpath "$1")
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${2:-$HERE/out/qwen3vl8b_forward_simulation_refinement}
# The submitted files are the answers after this many corrections, from the run with this seed for the sampled proposals
# (0 is the default seed of refine.py).
ROUNDS=${STEM_ROUNDS:-1}
SEED=${STEM_SEED:-0}
cd "$HERE"
pip install -r requirements.txt
if [ ! -d atomgpt ]; then git clone -b experiment-3-vision https://github.com/atomgptlab/atomgpt.git atomgpt; fi
git -C atomgpt checkout 518b066c18063d53281c111f4de18ee9b8ae5b9b
export PYTHONPATH=$HERE/atomgpt:$HERE/challenge${PYTHONPATH:+:$PYTHONPATH}
# The training labels are read for one purpose only: the longest label sets the maximum length of a generated answer.
python challenge/prepare_train.py
python challenge/prepare_test.py
mkdir -p data/adapter
for FILE in adapter_config.json adapter_model.safetensors; do
  if [ ! -s data/adapter/$FILE ]; then
    curl -L --fail -o data/adapter/$FILE https://github.com/crhysc/microscopygpt-stem-refinement/releases/download/v1.0/$FILE
  fi
done
# Deterministic GPU algorithms and a fixed batch size: without them two runs of the same generation give different
# texts for many records, because the GPU libraries may choose among algorithms that round differently.
export STEM_DETERMINISTIC=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
python challenge/refine.py --adapter data/adapter --out_dir out/refine_test --split test --batch_size 16 --processes 16 \
  --restart_threshold 0.93 --samples 8 --temperature 0.7 --top_p 0.95 --second_samples 8 --second_temperature 1.0 \
  --accept_margin 0.01 --max_corrections $ROUNDS --seed $SEED
STEM_BENCHMARK_DIR=$LEADERBOARD/jarvis_leaderboard/benchmarks/AI/AtomGen python challenge/make_submission.py out/refine_test/round_$ROUNDS.jsonl "$OUT"
