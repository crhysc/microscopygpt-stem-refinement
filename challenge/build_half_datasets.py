"""Write the two first-proposal datasets of strategy B: each holds one half of the training records.

Usage: STEM_MEASURED_LATTICE=1 python build_half_datasets.py
Without STEM_MEASURED_LATTICE=1 the input is the formula sentence alone, and the folders are half_0_without_measured and
half_1_without_measured (for the instance of the method in which no measured lattice is given to the model).
The 3,155 training records are split into two halves with a fixed seed (data/halves.json). The adapter trained on one
half later writes first proposals for the records of the other half, so that no adapter proposes for a record it
trained on. Writes data/datasets/half_0 and data/datasets/half_1 in the trainer's format (validation and test hold the
first 8 examples and are unused).
"""
import json
from pathlib import Path

import numpy as np
from datasets import Dataset, DatasetDict, Features, Image, Value

import forward_tool as ft
from picture import build_picture
from prompts import FIRST_INSTRUCTION, first_input

ROOT = Path(__file__).resolve().parents[1]
FEATURES = Features({"instruction": Value("string"), "input": Value("string"), "output": Value("string"),
                     "id": Value("string"), "image": Image()})

meta = json.loads((ROOT / "data/train/train_meta.json").read_text())
images = np.load(ROOT / "data/train/train_images.npy")
measured = json.loads((ROOT / "data/measure/measured_train.json").read_text()) if ft.MEASURED else [None] * len(meta)
order = np.random.default_rng(20261220).permutation(len(meta)).tolist()
halves = [sorted(order[:len(meta) // 2 + 1]), sorted(order[len(meta) // 2 + 1:])]
assert json.loads((ROOT / "data/halves.json").read_text()) == halves if (ROOT / "data/halves.json").exists() else True
(ROOT / "data/halves.json").write_text(json.dumps(halves))
SUFFIX = "" if ft.MEASURED else "_without_measured"
for k, half in enumerate(halves):
    rows = [{"instruction": FIRST_INSTRUCTION, "input": first_input(meta[i]["question"], measured[i]), "output": meta[i]["answer"].strip(),
             "id": meta[i]["id"], "image": build_picture(images[i])} for i in half]
    DatasetDict({"train": Dataset.from_list(rows, features=FEATURES),
                 "validation": Dataset.from_list(rows[:8], features=FEATURES),
                 "test": Dataset.from_list(rows[:8], features=FEATURES)}).save_to_disk(str(ROOT / f"data/datasets/half_{k}{SUFFIX}"))
    print("half", k, len(rows), "records")
print(rows[0]["instruction"]); print(rows[0]["input"]); print(repr(rows[0]["output"]))
