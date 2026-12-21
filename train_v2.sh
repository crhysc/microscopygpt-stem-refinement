#!/bin/bash
# Train the adapter of the contribution qwen3vl8b_forward_simulation_refinement_v2 (release v2.0 of this repository).
# Usage: bash train_v2.sh
# The training continues from the adapter of the first contribution (release v1.0) on 29,416 examples made from the
# 3,155 training records. It needs one GPU and about 32 CPU cores for building the data. On one NVIDIA GB10 the data
# take about an hour and a half and the training about 9 seconds per optimizer step; the released adapter is the checkpoint after
# 4,000 of the 7,354 steps (data/runs/mixed_report_measured/outputs/checkpoint-4000), reached after about 10 hours.
# The learning rate falls linearly over all 7,354 steps, so the configuration must not be shortened to 4,000 steps.
# Set STEM_SKIP_INSTALL=1 when the packages of requirements.txt are already installed, and STEM_ONLY_DATA=1 to stop
# after the data are built.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
PROCESSES=${STEM_PROCESSES:-32}
cd "$HERE"
if [ "${STEM_SKIP_INSTALL:-0}" != 1 ]; then pip install -r requirements.txt; fi
if [ ! -d atomgpt ]; then git clone -b experiment-3-vision https://github.com/atomgptlab/atomgpt.git atomgpt; fi
git -C atomgpt checkout 518b066c18063d53281c111f4de18ee9b8ae5b9b
export PYTHONPATH=$HERE/atomgpt:$HERE/challenge${PYTHONPATH:+:$PYTHONPATH}

# 1. The training split (the test split is not read by this script).
python challenge/prepare_train.py

# 2. Correction examples: deliberately wrong copies of the training labels (seeded), each with the report of the
#    forward modeling tool for that copy against the real training image.
if [ ! -s data/mixed/corrections.jsonl ]; then python challenge/build_corrections.py $PROCESSES; fi

# 3. The lattice that the tool measures from each training image alone, and the same reports with that measurement.
if [ ! -s data/measure/measured_train.json ]; then python challenge/build_measured_texts.py train $PROCESSES; fi
if [ ! -s data/mixed/corrections_measured.jsonl ]; then python challenge/add_measured_to_corrections.py; fi

# 4. The dataset of 7,354 first-structure examples and 22,062 correction examples. STEM_MEASURED_FIRST=0 keeps the
#    measured lattice out of the first-structure examples: it appears in the reports of the correction examples only.
export STEM_MEASURED_LATTICE=1 STEM_MEASURED_FIRST=0
if [ ! -d data/datasets/mixed_report_measured ]; then
  STEM_CORRECTIONS=$HERE/data/mixed/corrections_measured.jsonl python challenge/build_mixed_dataset.py mixed_report_measured 0,1,2,3,4,5
fi
if [ "${STEM_ONLY_DATA:-0}" = 1 ]; then exit 0; fi

# 5. The adapter of the first contribution, from which the training continues.
mkdir -p data/adapter
for FILE in adapter_config.json adapter_model.safetensors; do
  if [ ! -s data/adapter/$FILE ]; then
    curl -L --fail -o data/adapter/$FILE https://github.com/crhysc/microscopygpt-stem-refinement/releases/download/v1.0/$FILE
  fi
done

# 6. One pass over the dataset with batch size 4 and a checkpoint every 500 steps, with deterministic GPU algorithms.
STEM_RUN_NAME=mixed_report_measured STEM_SAVE_STEPS=500 python challenge/runs/mixed_v2/write_config.py 29416 $HERE/data/adapter 4 1
export STEM_DETERMINISTIC=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 STEM_CHECK_ROUNDS=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p data/runs/mixed_report_measured
cd challenge/runs/mixed_v2
python $HERE/challenge/train.py --config_name $HERE/challenge/runs/mixed_v2/config_mixed_report_measured.json
echo "The released adapter is $HERE/data/runs/mixed_report_measured/outputs/checkpoint-4000 (adapter_config.json and adapter_model.safetensors)."
echo "To write the benchmark files with it: STEM_ADAPTER=$HERE/data/runs/mixed_report_measured/outputs/checkpoint-4000 bash reproduce_v2.sh PATH_OF_A_JARVIS_LEADERBOARD_CHECKOUT"
