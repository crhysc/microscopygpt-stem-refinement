"""Write the first-proposal dataset in the trainer's format (datasets.save_to_disk).

train: all 3,155 training records. validation: the first 8 training records again (unused, because early
stopping is off). test: the 352 test records. Columns: instruction, input, output, id, image.
"""
import json
import shutil
from pathlib import Path

import numpy as np
from datasets import Dataset, DatasetDict, Features, Image, Value

from picture import build_picture
from prompts import FIRST_INSTRUCTION, formula_sentence

ROOT = Path(__file__).resolve().parents[1]
FEATURES = Features({"instruction": Value("string"), "input": Value("string"), "output": Value("string"),
                     "id": Value("string"), "image": Image()})


def rows(split):
    meta = json.loads((ROOT / f"data/{split}/{split}_meta.json").read_text())
    images = np.load(ROOT / f"data/{split}/{split}_images.npy")
    return [{"instruction": FIRST_INSTRUCTION, "input": formula_sentence(r["question"]), "output": r["answer"].strip(),
             "id": r["id"], "image": build_picture(images[r["index"]])} for r in meta]


train = rows("train")
test = rows("test")
folder = ROOT / "data/datasets/first_proposal"
if folder.exists():
    shutil.rmtree(folder)
DatasetDict({"train": Dataset.from_list(train, features=FEATURES),
             "validation": Dataset.from_list(train[:8], features=FEATURES),
             "test": Dataset.from_list(test, features=FEATURES)}).save_to_disk(str(folder))
print(len(train), 8, len(test))
print(train[0]["instruction"]); print(train[0]["input"]); print(repr(train[0]["output"]))
train[0]["image"].save(ROOT / "data/datasets/example_picture_train0.png")
