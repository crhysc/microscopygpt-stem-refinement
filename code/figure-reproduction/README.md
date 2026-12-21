# Table reproduction map

The report `paper/main.tex` has three tables and no figures. Commands run from the repository root. The method's code is in `challenge/`; this folder holds only the scripts that recompute the tables.

| Table | Content | Script | Inputs | Output | Status | Notes |
|---|---|---|---|---|---|---|
| Table 1 | Test MAE of both entries on a, b, c and the angles | `code/figure-reproduction/table1_table2_test_errors.py` (grouped wrapper for Tables 1 and 2) | `data/submitted/` | printed text | reproduced from the submitted files | Writing the submitted files again needs `reproduce.sh` and `reproduce_v2.sh` (one GPU, about 45 minutes each). |
| Table 2 | Records within 0.01 angstrom, records above 0.1 angstrom and the largest error on a | same script | `data/submitted/` | printed text | reproduced from the submitted files | Same as Table 1. |
| Table 3 | Test MAE on a per checkpoint of the second training | `code/figure-reproduction/table3_checkpoint_scores.py` | `data/checkpoint_scores.json` | printed text | staged record only; blocked by heavy compute | A fresh reproduction needs `train_v2.sh` (about 16 hours for all 7,354 steps on one NVIDIA GB10) and one run of `reproduce_v2.sh` per checkpoint with `STEM_ADAPTER` and `STEM_ROUNDS=2`. The training was run once. |

## Quick claim checks

1. Claim: the second entry has a test MAE on lattice parameter a of 0.0081 angstrom (abstract and Table 1). Check: `python code/figure-reproduction/table1_table2_test_errors.py`. Expected: `a 0.0081` for `qwen3vl8b_forward_simulation_refinement_v2` over 352 records. Evidence level: recomputed from the submitted predictions and the benchmark's targets in the same file.
2. Claim: the first entry has 0.0218 angstrom (Table 1). Same command. Expected: `a 0.0218`.
3. Claim: 341 against 332 of 352 records are within 0.01 angstrom, and 4 against 8 are above 0.1 angstrom (Table 2). Same command.
4. Claim: only the checkpoint after 4,000 steps is below 0.01 angstrom after one correction (Table 3). Check: `python code/figure-reproduction/table3_checkpoint_scores.py`. Expected last line: `[4000]`. Evidence level: staged record of the author's runs, not recomputed.
5. The MAE of the first structures (0.2258 and 0.1887 angstrom, section Results) is not checkable from the staged files, because the first structures are not staged. A check needs a run of `reproduce.sh` or `reproduce_v2.sh`, which writes `out/refine_test/round_0.jsonl` or `out/refine_test_v2/round_0.jsonl`.
