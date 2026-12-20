#!/bin/bash
# For every checkpoint that the run mixed_v2 saves, submit one fresh inference job that runs the loop of strategy A
# on the test split (challenge/runs/strategy_a/run.sbatch). Run it in a detached tmux session on the login node:
#   tmux new -d -s watch_v2 "challenge/runs/mixed_v2/watch_checkpoints.sh RUN_NAME"
# RUN_NAME is the folder under data/runs whose outputs/checkpoint-N folders are watched (default mixed_v2).
# The scores are collected by challenge/runs/mixed_v2/collect_scores.py.
P=/data/ccamp104/repositories/christmas-microscopy-challenge
RUN_NAME=${1:-mixed_v2}
ARGS=${STEM_EVAL_ARGS:---split test --max_corrections 2 --processes 16 --batch_size 16 --restart_threshold 0.93 --samples 8 --temperature 0.7 --second_samples 8 --second_temperature 1.0 --accept_margin 0.01}
mkdir -p $P/data/runs/$RUN_NAME/evals
while true; do
  for folder in $P/data/runs/$RUN_NAME/outputs/checkpoint-*; do
    [ -f $folder/adapter_model.safetensors ] || continue
    step=${folder##*checkpoint-}
    marker=$P/data/runs/$RUN_NAME/evals/step_$step.submitted
    [ -f $marker ] && continue
    # the file must be complete: not changed during the last minute
    [ $(( $(date +%s) - $(stat -c %Y $folder/adapter_model.safetensors) )) -ge 60 ] || continue
    job=$(cd $P/challenge/runs/strategy_a && sbatch --parsable --job-name=stem_eval_${RUN_NAME}_$step \
          --export=ALL,NAME=${RUN_NAME}_step_$step,ADAPTER=$folder,ARGS="$ARGS",STEM_MEASURED_LATTICE=${STEM_MEASURED_LATTICE:-1} run.sbatch)
    echo "$job" > $marker
    echo "$(date) submitted job $job for step $step"
  done
  sleep 60
done
