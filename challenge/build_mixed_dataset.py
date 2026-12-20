"""Write the mixed dataset (first-proposal examples and correction examples) in the trainer's format.

Usage: python build_mixed_dataset.py NAME PASSES [EXTRA_JSONL ...]
  NAME     the folder data/datasets/NAME is written
  PASSES   comma-separated passes of data/mixed/corrections.jsonl to use, for example 0,1,2,3,4,5
  EXTRA    further JSON lines files of correction examples (index, previous, report), for example made from the model's own proposals

For every record and pass there is one first-proposal example next to the correction examples of that pass.
train: all examples, shuffled. validation and test: the first 8 examples (unused; the test split of the challenge is
handled by refine.py).
"""
import io
import os
import json
import random
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from datasets import Dataset, DatasetDict, Features, Image, Value, concatenate_datasets

from picture import build_picture
import forward_tool as ft
from prompts import CORRECTION_INSTRUCTION, FIRST_INSTRUCTION, correction_input, first_input

ROOT = Path(__file__).resolve().parents[1]
FEATURES = Features({"instruction": Value("string"), "input": Value("string"), "output": Value("string"),
                     "id": Value("string"), "image": Image()})
meta = json.loads((ROOT / "data/train/train_meta.json").read_text())
images = np.load(ROOT / "data/train/train_images.npy", mmap_mode="r")
# with STEM_MEASURED_LATTICE=1 the first-proposal input carries the lattice measured from the image alone
measured = json.loads((ROOT / "data/measure/measured_train.json").read_text()) if ft.MEASURED else [None] * len(meta)


def png(i):
    buffer = io.BytesIO()
    build_picture(np.array(images[i])).save(buffer, format="PNG")
    return buffer.getvalue()


if __name__ == "__main__":
    name = sys.argv[1]
    passes = {int(p) for p in sys.argv[2].split(",")}
    corrections = [json.loads(line) for line in open(os.environ.get("STEM_CORRECTIONS", ROOT / "data/mixed/corrections.jsonl"))]
    corrections = [c for c in corrections if c["pass"] in passes]
    for extra in sys.argv[3:]:
        corrections += [json.loads(line) for line in open(extra)]
    with Pool(32) as pool:
        pictures = pool.map(png, range(len(meta)), chunksize=16)
    rows = []
    for i, p in sorted({(c["index"], c["pass"]) for c in corrections if "pass" in c}):
        r = meta[i]
        rows.append({"instruction": FIRST_INSTRUCTION, "input": first_input(r["question"], measured[i]), "output": r["answer"].strip(),
                     "id": r["id"], "image": {"bytes": pictures[i], "path": None}})
    n_first = len(rows)
    for c in corrections:
        r = meta[c["index"]]
        rows.append({"instruction": CORRECTION_INSTRUCTION, "input": correction_input(r["question"], c["previous"], c["report"]),
                     "output": r["answer"].strip(), "id": r["id"], "image": {"bytes": pictures[c["index"]], "path": None}})
    random.Random(20261220).shuffle(rows)
    folder = ROOT / "data/datasets" / name
    # One Arrow array cannot hold more than 2 GB of picture bytes, so the training split is built in pieces.
    train = concatenate_datasets([Dataset.from_list(rows[i:i + 4000], features=FEATURES) for i in range(0, len(rows), 4000)])
    DatasetDict({"train": train,
                 "validation": Dataset.from_list(rows[:8], features=FEATURES),
                 "test": Dataset.from_list(rows[:8], features=FEATURES)}).save_to_disk(str(folder))
    print("first-proposal examples", n_first, "correction examples", len(rows) - n_first, "total", len(rows))
    print("longest input (characters)", max(len(r["input"]) for r in rows))
