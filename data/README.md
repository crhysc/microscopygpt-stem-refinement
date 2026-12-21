# Data

## External dataset (required for inference and training)

- What it is: the benchmark dataset `knc6/microscopygpt-c2db-stem` on Hugging Face, with 3,155 training records and 352 test records. Each record holds a simulated STEM image (256 by 256 pixels), a question with the chemical formula, and the answer (lattice lengths and angles, atom types, fractional coordinates, Miller index).
- URL: https://huggingface.co/datasets/knc6/microscopygpt-c2db-stem
- Download commands, from the repository root, with the environment of `environment/README.md`: `python challenge/prepare_train.py` and `python challenge/prepare_test.py`. The entry-point scripts run them.
- Local destination: `data/download/`, `data/train/` and `data/test/` (not committed).
- Used by: `reproduce.sh`, `reproduce_v2.sh` (test images; the training labels only set the maximum answer length) and `train_v2.sh` (training split only).

## External adapters (required for inference)

- The LoRA adapters are attached to the releases `v1.0` (first entry) and `v2.0` (second entry) of this repository. `reproduce.sh` and `reproduce_v2.sh` download them to `data/adapter/` and `data/adapter_v2/`.

## Files in this folder

- `data/submitted/qwen3vl8b_forward_simulation_refinement/` and `data/submitted/qwen3vl8b_forward_simulation_refinement_v2/`: the seven prediction files of each entry, as submitted in pull requests 59 and 64 of atomgptlab/jarvis_leaderboard. Each file lists, for the 352 test records, the id, the benchmark's target and the prediction. They were written by `challenge/make_submission.py` from the structures that the model wrote. Used by Tables 1 and 2 of the report.
- `data/checkpoint_scores.json`: the test MAE on lattice parameter a of every saved checkpoint of the training of the second entry, from one deterministic run of the loop per checkpoint. Used by Table 3 of the report.

## Quick checks

- `python code/figure-reproduction/table1_table2_test_errors.py` recomputes Tables 1 and 2 from `data/submitted/`. Expected: MAE on a of 0.0218 and 0.0081 angstrom, and 332 and 341 of 352 records within 0.01 angstrom.
- `python code/figure-reproduction/table3_checkpoint_scores.py` prints Table 3. Expected: step 4000 is the only checkpoint below 0.01 angstrom after one correction (0.0081).
