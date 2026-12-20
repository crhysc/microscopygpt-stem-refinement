"""Add the lattice measured from the image alone to the reports of data/mixed/corrections.jsonl (strategy C).

Usage: python add_measured_to_corrections.py [N_CHECK]
The reports of the wrong copies were written before the measured lattice existed. The rest of a report does not depend
on the measured lattice, so the lines are inserted where forward_tool.run_tool puts them (before the list of other
cells of the fitted lattice), which gives the same text as running build_corrections.py again with
STEM_MEASURED_LATTICE=1. N_CHECK reports (default 40) are compared with a fresh call of the tool.
Writes data/mixed/corrections_measured.jsonl.
"""
import json
import sys
from pathlib import Path

import numpy as np

import forward_tool as ft
from prompts import formula_of

ROOT = Path(__file__).resolve().parents[1]
meta = json.loads((ROOT / "data/train/train_meta.json").read_text())
images = np.load(ROOT / "data/train/train_images.npy", mmap_mode="r")
measured = json.loads((ROOT / "data/measure/measured_train.json").read_text())


def with_measured(report, index):
    lines = report.split("\n")
    if lines[0].startswith("The image is blank") or "The previous structure could not be read." in lines:
        return report
    block = measured[index].split("\n")
    for marker in ("Other cells that describe the fitted lattice:", "Strongest repeat distances in the Fourier transform"):
        for k, line in enumerate(lines):
            if line.startswith(marker):
                return "\n".join(lines[:k] + block + lines[k:])
    return "\n".join(lines + block)


if __name__ == "__main__":
    n_check = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    rows = [json.loads(line) for line in open(ROOT / "data/mixed/corrections.jsonl")]
    for row in rows:
        row["report"] = with_measured(row["report"], row["index"])
    for row in [rows[k] for k in np.random.default_rng(5).choice(len(rows), n_check, replace=False)]:
        fresh = ft.run_tool(np.array(images[row["index"]]), row["previous"], formula_of(meta[row["index"]]["question"]), measured=True)["report"]
        assert fresh == row["report"], (row["index"], fresh, row["report"])
    with open(ROOT / "data/mixed/corrections_measured.jsonl", "w") as out:
        for row in rows:
            out.write(json.dumps(row) + "\n")
    print("reports", len(rows), "checked against a fresh call of the tool", n_check)
