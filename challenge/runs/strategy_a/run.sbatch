#!/bin/bash
#SBATCH --job-name=stem_strategy_a
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=atomgptlab03,atomgptlab05
#SBATCH --time=06:00:00
#SBATCH --output=/data/ccamp104/repositories/christmas-microscopy-challenge/data/runs/strategy_a/%x_%j.out
# A fresh inference run of the loop that starts over when the tool says that the structure does not explain the image
# (strategy A; challenge/refine.py with --restart_threshold), from the folder that becomes the public repository.
# Variables: NAME (the output folder data/runs/strategy_a/NAME), ADAPTER (a folder with the two adapter files, relative
# to the release folder or absolute), ARGS (the options of refine.py after --adapter and --out_dir).
set -uo pipefail
export HF_HOME=/data/ccamp104/hf_cache HF_HUB_DISABLE_PROGRESS_BARS=1 TQDM_DISABLE=1 PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# deterministic GPU algorithms: without them two runs of the same greedy generation differ in more than half of the answers
export STEM_DETERMINISTIC=${STEM_DETERMINISTIC:-1} CUBLAS_WORKSPACE_CONFIG=:4096:8
REL=/data/ccamp104/repositories/christmas-microscopy-challenge/release/microscopygpt-stem-refinement
RUN=/data/ccamp104/repositories/christmas-microscopy-challenge/data/runs/strategy_a/$NAME
PY=/data/ccamp104/envs/atomgpt-arm-exp3/bin/python
export PYTHONPATH=$REL/atomgpt:$REL/challenge
mkdir -p $RUN
cd $REL
echo "node $(hostname), job $SLURM_JOB_ID, start $(date), available MB $(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)"
echo "NAME=$NAME ADAPTER=$ADAPTER ARGS=$ARGS"
(while true; do echo "$(date +%H:%M:%S) available MB $(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)"; sleep 30; done) > $RUN/memory_${SLURM_JOB_ID}.log 2>&1 &
MEMLOG=$!
$PY challenge/refine.py --adapter $ADAPTER --out_dir $RUN $ARGS
echo "refine.py exit status $?, end $(date)"
kill $MEMLOG
