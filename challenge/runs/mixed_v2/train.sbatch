#!/bin/bash
#SBATCH --job-name=stem_mixed_v2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=atomgptlab03,atomgptlab05
#SBATCH --time=2-00:00:00
#SBATCH --output=/data/ccamp104/repositories/christmas-microscopy-challenge/data/runs/mixed_v2/%x_%j.out
# The updated training run (strategies B and C): continued from the best weights so far on the dataset mixed_v2.
# No check runs inside the training process; every saved checkpoint gets a fresh inference job.
# For another run name: sbatch --job-name=stem_NAME --output=.../data/runs/NAME/%x_%j.out --export=ALL,RUN_NAME=NAME,CONFIG=.../config_NAME.json train.sbatch
set -uo pipefail
export HF_HOME=/data/ccamp104/hf_cache HF_HUB_DISABLE_PROGRESS_BARS=1 TQDM_DISABLE=1 PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True STEM_MEASURED_LATTICE=${STEM_MEASURED_LATTICE:-1} STEM_CHECK_ROUNDS=0 STEM_CHECK_PROCESSES=2
P=/data/ccamp104/repositories/christmas-microscopy-challenge
export PYTHONPATH=/data/ccamp104/repositories/atomgpt-experiment-3:/data/ccamp104/repositories/charbench/atombench:$P/challenge
PY=/data/ccamp104/envs/atomgpt-arm-exp3/bin/python
RUN=$P/data/runs/${RUN_NAME:-mixed_v2}
mkdir -p $RUN
CONFIG=${CONFIG:-$P/challenge/runs/mixed_v2/config.json}
cd $P/challenge/runs/mixed_v2
echo "node $(hostname), job $SLURM_JOB_ID, start $(date), available MB $(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo), config $CONFIG"
(while true; do echo "$(date +%H:%M:%S) available MB $(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)"; sleep 30; done) > $RUN/memory_${SLURM_JOB_ID}.log 2>&1 &
MEMLOG=$!
for ATTEMPT in 1 2 3 4; do
  echo "TRAINING ATTEMPT $ATTEMPT starts at $(date)"
  if $PY $P/challenge/train.py --config_name $CONFIG; then break; fi
  echo "TRAINING ATTEMPT $ATTEMPT EXITED WITH AN ERROR at $(date); lowest available memory so far: $(sort -k4 -n $RUN/memory_${SLURM_JOB_ID}.log | head -1)"
  sleep 30
done
kill $MEMLOG
echo "end $(date)"
