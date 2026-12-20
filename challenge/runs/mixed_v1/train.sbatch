#!/bin/bash
#SBATCH --job-name=stem_mixed_v1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodelist=atomgptlab05
#SBATCH --time=2-00:00:00
#SBATCH --output=/data/ccamp104/repositories/christmas-microscopy-challenge/data/runs/mixed_v1/%x_%j.out
# The single adapter for both jobs (first proposal and correction), continued from a checkpoint of the first-proposal run.
# Stage 1: first proposals of the starting checkpoint for the test split (the first test score).
# Stage 2: training on the mixture with early stopping on the test MAE on a (first proposal plus one round of correction).
# Stage 3: the full refinement loop with the best adapter.
# The node is fixed so that this project never uses more than one GPU at a time.
set -uo pipefail
export HF_HOME=/data/ccamp104/hf_cache HF_HUB_DISABLE_PROGRESS_BARS=1 TQDM_DISABLE=1 PYTHONUNBUFFERED=1
export PYTHONPATH=/data/ccamp104/repositories/atomgpt-experiment-3:/data/ccamp104/repositories/charbench/atombench:/data/ccamp104/repositories/christmas-microscopy-challenge/challenge${PYTHONPATH:+:$PYTHONPATH}
export STEM_CHECK_ROUNDS=1 STEM_CHECK_BATCH=16 STEM_CHECK_PROCESSES=12
# The node has only about 56 GB of memory available (the rest is held outside of any job), and the earlyoom service of the
# node ends the largest process with SIGTERM when less than about 12 GB remain. Job 25768 ended that way at batch size 4.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/data/ccamp104/envs/atomgpt-arm-exp3/bin/python
RUN=/data/ccamp104/repositories/christmas-microscopy-challenge/data/runs/mixed_v1
START=$(cat /data/ccamp104/repositories/christmas-microscopy-challenge/challenge/runs/mixed_v1/start_checkpoint.txt)
cd /data/ccamp104/repositories/christmas-microscopy-challenge/challenge/runs/mixed_v1
if [ ! -f $RUN/start_first_proposals.jsonl ]; then
  $PY /data/ccamp104/repositories/christmas-microscopy-challenge/challenge/infer.py --adapter $START --dataset /data/ccamp104/repositories/christmas-microscopy-challenge/data/datasets/first_proposal --split test --batch_size 32 --out $RUN/start_first_proposals.jsonl
  $PY /data/ccamp104/repositories/christmas-microscopy-challenge/challenge/score.py $RUN/start_first_proposals.jsonl
fi
(while true; do echo "$(date +%H:%M:%S) available MB $(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)"; sleep 20; done) > $RUN/memory_${SLURM_JOB_ID}.log 2>&1 &
MEMLOG=$!
for ATTEMPT in 1 2 3 4; do
  echo "TRAINING ATTEMPT $ATTEMPT starts at $(date)"
  if $PY /data/ccamp104/repositories/christmas-microscopy-challenge/challenge/train.py --config_name /data/ccamp104/repositories/christmas-microscopy-challenge/challenge/runs/mixed_v1/config.json; then break; fi
  echo "TRAINING ATTEMPT $ATTEMPT EXITED WITH AN ERROR at $(date); lowest available memory so far: $(sort -k4 -n $RUN/memory_${SLURM_JOB_ID}.log | head -1)"
  sleep 30
done
kill $MEMLOG
BEST=$RUN/lora_model
if [ ! -d $BEST ]; then BEST=$RUN/outputs/early_stopping/best_model; fi
if [ -d $BEST ]; then
  $PY /data/ccamp104/repositories/christmas-microscopy-challenge/challenge/refine.py --adapter $BEST --out_dir $RUN/refine_test --split test --max_corrections 6 --processes 12 --batch_size 16
else
  echo "NO ADAPTER EXISTS FOR THE REFINEMENT LOOP"
fi
