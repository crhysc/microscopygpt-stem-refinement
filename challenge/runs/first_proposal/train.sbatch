#!/bin/bash
#SBATCH --job-name=stem_first_proposal
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=atomgptlab03
#SBATCH --time=23:59:00
#SBATCH --output=/data/ccamp104/repositories/christmas-microscopy-challenge/data/runs/first_proposal/%x_%j.out
# First proposal alone: picture and formula in, label out. 3,155 training records, 5 passes.
set -euo pipefail
export HF_HOME=/data/ccamp104/hf_cache HF_HUB_DISABLE_PROGRESS_BARS=1 TQDM_DISABLE=1
export PYTHONPATH=/data/ccamp104/repositories/atomgpt-experiment-3:/data/ccamp104/repositories/charbench/atombench:/data/ccamp104/repositories/christmas-microscopy-challenge/challenge${PYTHONPATH:+:$PYTHONPATH}
PY=/data/ccamp104/envs/atomgpt-arm-exp3/bin/python
cd /data/ccamp104/repositories/christmas-microscopy-challenge/challenge/runs/first_proposal
$PY -m atomgpt.inverse_models.inverse_vision --config_name /data/ccamp104/repositories/christmas-microscopy-challenge/challenge/runs/first_proposal/config.json
$PY /data/ccamp104/repositories/christmas-microscopy-challenge/challenge/infer.py --adapter /data/ccamp104/repositories/christmas-microscopy-challenge/data/runs/first_proposal/lora_model --dataset /data/ccamp104/repositories/christmas-microscopy-challenge/data/datasets/first_proposal --split test --out /data/ccamp104/repositories/christmas-microscopy-challenge/data/runs/first_proposal/test_first_proposals.jsonl
$PY /data/ccamp104/repositories/christmas-microscopy-challenge/challenge/score.py /data/ccamp104/repositories/christmas-microscopy-challenge/data/runs/first_proposal/test_first_proposals.jsonl
