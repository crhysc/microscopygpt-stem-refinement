"""Make correction examples from the model's own proposals for training records (HANDOFF.md section 8, item 6).

Usage: python build_corrections_from_proposals.py PROPOSALS_JSONL OUT_JSONL N_PROCESSES
PROPOSALS_JSONL holds id and answer for training records. The tool is run on each proposal against the real training
image. A proposal that equals its label is kept too (the target is then the same text). The output lines have the
fields that build_mixed_dataset.py reads from an extra file: index, id, kind, previous, report, fitted.
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import forward_tool as ft
from prompts import formula_of

ROOT = Path(__file__).resolve().parents[1]
meta = json.loads((ROOT / "data/train/train_meta.json").read_text())
by_id = {r["id"]: r for r in meta}
images = np.load(ROOT / "data/train/train_images.npy", mmap_mode="r")


def work(row):
    record = by_id[row["id"]]
    text = row["answer"].strip()
    if ft.parse_structure(text) is None:
        return None
    result = ft.run_tool(np.array(images[record["index"]]), text, formula_of(record["question"]))
    f = result["fitted"]
    return {"index": record["index"], "id": record["id"], "kind": "own proposal", "previous": text, "report": result["report"],
            "fitted": None if f is None else {k: f[k] for k in ("a", "b", "gamma", "real_after", "real_before")}}


if __name__ == "__main__":
    rows = [json.loads(line) for line in open(sys.argv[1])]
    with Pool(int(sys.argv[3])) as pool:
        results = pool.map(work, rows, chunksize=4)
    kept = [r for r in results if r is not None]
    with open(sys.argv[2], "w") as out:
        for r in kept:
            out.write(json.dumps(r) + "\n")
    print("proposals", len(rows), "written", len(kept))
