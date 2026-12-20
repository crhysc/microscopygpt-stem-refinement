#!/bin/bash
#SBATCH --job-name=stem_determinism
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=atomgptlab03,atomgptlab05
#SBATCH --time=01:00:00
#SBATCH --output=/data/ccamp104/repositories/christmas-microscopy-challenge/data/runs/determinism/%x_%j.out
# Does the same greedy generation give the same answers twice? Variables: NAME (output file), DET (1 to ask for
# deterministic GPU algorithms, 0 for the libraries' own choice).
set -uo pipefail
export HF_HOME=/data/ccamp104/hf_cache HF_HUB_DISABLE_PROGRESS_BARS=1 TQDM_DISABLE=1 PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export STEM_DETERMINISTIC=$DET
if [ "$DET" = "1" ]; then export CUBLAS_WORKSPACE_CONFIG=:4096:8; fi
REL=/data/ccamp104/repositories/christmas-microscopy-challenge/release/microscopygpt-stem-refinement
RUN=/data/ccamp104/repositories/christmas-microscopy-challenge/data/runs/determinism
PY=/data/ccamp104/envs/atomgpt-arm-exp3/bin/python
export PYTHONPATH=$REL/atomgpt:$REL/challenge
cd $REL
echo "node $(hostname), job $SLURM_JOB_ID, start $(date), NAME=$NAME DET=$DET"
$PY challenge/tests/determinism.py data/adapter 96 $RUN/$NAME.json 16
echo "exit status $?, end $(date)"
