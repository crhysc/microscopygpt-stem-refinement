"""Write the first-proposal dataset with the lattice measured from the image alone in the input, for ALL training records.

Usage: STEM_MEASURED_LATTICE=1 python build_first_proposal_measured_dataset.py
Writes data/datasets/first_proposal_measured in the trainer's format: train holds the 3,155 training records, validation
and test hold the first 8 of them and are unused. The examples are the same as those of build_half_datasets.py, which
writes one dataset per half of the training records.
"""
import json
from pathlib import Path

import numpy as np
from datasets import Dataset, DatasetDict, Features, Image, Value

import forward_tool as ft
from picture import build_picture
from prompts import FIRST_INSTRUCTION, first_input

assert ft.MEASURED, "set STEM_MEASURED_LATTICE=1"
ROOT = Path(__file__).resolve().parents[1]
FEATURES = Features({"instruction": Value("string"), "input": Value("string"), "output": Value("string"),
                     "id": Value("string"), "image": Image()})
meta = json.loads((ROOT / "data/train/train_meta.json").read_text())
images = np.load(ROOT / "data/train/train_images.npy")
measured = json.loads((ROOT / "data/measure/measured_train.json").read_text())
rows = [{"instruction": FIRST_INSTRUCTION, "input": first_input(r["question"], measured[i]), "output": r["answer"].strip(),
         "id": r["id"], "image": build_picture(images[i])} for i, r in enumerate(meta)]
DatasetDict({"train": Dataset.from_list(rows, features=FEATURES),
             "validation": Dataset.from_list(rows[:8], features=FEATURES),
             "test": Dataset.from_list(rows[:8], features=FEATURES)}).save_to_disk(str(ROOT / "data/datasets/first_proposal_measured"))
print(len(rows), "records")
print(rows[0]["instruction"]); print(rows[0]["input"]); print(repr(rows[0]["output"]))
