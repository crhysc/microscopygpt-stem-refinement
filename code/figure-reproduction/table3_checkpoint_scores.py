"""Print Table 3 of paper/main.tex from data/checkpoint_scores.json.

Usage, from the repository root: python code/figure-reproduction/table3_checkpoint_scores.py
The file holds the test MAE on lattice parameter a of every saved checkpoint of the training of the second
contribution. This script only reads that record; producing it again needs the training (train_v2.sh) and one run of
the loop per checkpoint (reproduce_v2.sh with STEM_ADAPTER and STEM_ROUNDS=2).
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

if __name__ == "__main__":
    record = json.loads((ROOT / "data/checkpoint_scores.json").read_text())
    print("step   first structures   after correction 1   after correction 2")
    for step, first, chosen, one, two, share in record["rows"]:
        print(f"{step:5d}   {first:16.4f}   {one:18.4f}   {two:18.4f}")
    below = [row[0] for row in record["rows"] if row[3] < 0.01]
    print("checkpoints below 0.01 angstrom after one correction:", below)
