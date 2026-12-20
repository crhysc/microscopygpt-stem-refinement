#!/bin/bash
#SBATCH --job-name=stem_half
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=atomgptlab03,atomgptlab05
#SBATCH --time=06:00:00
#SBATCH --output=/data/ccamp104/repositories/christmas-microscopy-challenge/data/runs/halves/%x_%j.out
# Strategy B: a first-proposal adapter trained from the base model on one half of the training records (variable K, 0 or 1),
# 2 passes, with the lattice measured from the image alone in the input (strategy C). For the adapters without the
# measured lattice: K=0_without_measured (or 1_without_measured) and STEM_MEASURED_LATTICE=0.
set -uo pipefail
export HF_HOME=/data/ccamp104/hf_cache HF_HUB_DISABLE_PROGRESS_BARS=1 TQDM_DISABLE=1 PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True STEM_MEASURED_LATTICE=${STEM_MEASURED_LATTICE:-1}
P=/data/ccamp104/repositories/christmas-microscopy-challenge
export PYTHONPATH=/data/ccamp104/repositories/atomgpt-experiment-3:/data/ccamp104/repositories/charbench/atombench:$P/challenge
PY=/data/ccamp104/envs/atomgpt-arm-exp3/bin/python
mkdir -p $P/data/runs/halves/half_$K
cd $P/challenge/runs/halves
echo "node $(hostname), job $SLURM_JOB_ID, half $K, start $(date), available MB $(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)"
$PY $P/challenge/train.py --config_name $P/challenge/runs/halves/config_$K.json
echo "train.py exit status $?, end $(date)"
