# Environment

This file is the source of truth for recreating the computational environment of this publication.

## Summary

- Tested platform: Linux on aarch64 with one NVIDIA GB10 per machine, Python 3.10, December 2026. The scripts were not tested on other hardware.
- Primary toolchain: Python.
- Environment required: yes for `reproduce.sh`, `reproduce_v2.sh` and `train_v2.sh`; no for the table checks in `code/figure-reproduction/`, which use only the Python standard library.
- External requirements: one GPU with at least 24 GB of memory and about 16 CPU cores for inference; network access to GitHub and Hugging Face for the trainer, the base model, the dataset and the adapters. No licensed software is needed.

## Dependency Files

- `requirements.txt` at the repository root is the canonical dependency file. It pins the package versions of the runs.
- The trainer `atomgptlab/atomgpt` (branch `experiment-3-vision`, commit `518b066c18063d53281c111f4de18ee9b8ae5b9b`) is cloned by the scripts into `atomgpt/` and put on `PYTHONPATH`; it is not installed as a package.

## Setup From Repository Root

```sh
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

The three entry-point scripts run `pip install -r requirements.txt` themselves unless `STEM_SKIP_INSTALL=1` is set (`reproduce.sh` always runs it). Run Python commands with the `python` of the activated environment. The scripts set `PYTHONPATH` to `atomgpt` and `challenge`.

## Computational Requirements

| Command | Needs | Time on one NVIDIA GB10 |
|---|---|---|
| `python code/figure-reproduction/table1_table2_test_errors.py` | Python standard library | under a second |
| `bash reproduce.sh PATH_OF_A_JARVIS_LEADERBOARD_CHECKOUT` | one GPU, 16 CPU cores, downloads | about 45 minutes |
| `bash reproduce_v2.sh PATH_OF_A_JARVIS_LEADERBOARD_CHECKOUT` | one GPU, 16 CPU cores, downloads | about 40 minutes |
| `bash train_v2.sh` | one GPU, 32 CPU cores, downloads | about 1.5 hours for the data and about 10 hours to step 4,000 |

## Gitignored Local Artifacts

`atomgpt/`, `atomgpt_compiled_cache/`, `out/`, `.venv/`, `code/figure-reproduction/generated/`, and everything under `data/` except `data/README.md`, `data/submitted/` and `data/checkpoint_scores.json` are not committed. The scripts create them.

## Validation Evidence

| Command | Working directory | Result | Notes |
|---|---|---|---|
| `python code/figure-reproduction/table1_table2_test_errors.py` | repository root | passed | Prints the values of Tables 1 and 2 of the report. |
| `python code/figure-reproduction/table3_checkpoint_scores.py` | repository root | passed | Prints Table 3 from `data/checkpoint_scores.json`. |
| `tectonic paper/main.tex` (tectonic 0.17.0) | repository root | passed | Builds `paper/main.pdf`, four pages. Any LaTeX distribution with `booktabs`, `amsmath`, `geometry` and `hyperref` works too. |
| The loop of `reproduce.sh` (first entry) | author's cluster | passed | Two processes on two machines wrote identical files; MAE on a 0.0218. |
| The loop of `reproduce_v2.sh` (second entry) | author's cluster | passed once | One deterministic run; MAE on a 0.0081. The script itself was not run end to end in a fresh clone. |
| The data-building steps of `train_v2.sh` | a fresh copy on the author's cluster | in progress when this file was written | The training step was run once, before the script existed, with the same configuration. |
