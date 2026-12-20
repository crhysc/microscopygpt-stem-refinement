"""Download the train split of knc6/microscopygpt-c2db-stem and unpack it.

Writes data/download/train-00000-of-00001.parquet, data/train/train_images.npy (uint8, 3155 x 256 x 256)
and data/train/train_meta.json (index, id, c2db_id, answer, question). Existing files are left as they are.
"""
import io
import json
import shutil
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if (ROOT / "data/train/train_meta.json").exists() and (ROOT / "data/train/train_images.npy").exists():
    print("data/train already exists; nothing was written")
    raise SystemExit
target = ROOT / "data/download/train-00000-of-00001.parquet"
target.parent.mkdir(parents=True, exist_ok=True)
if not target.exists():
    found = hf_hub_download("knc6/microscopygpt-c2db-stem", "data/train-00000-of-00001.parquet", repo_type="dataset")
    shutil.copy(found, target)
rows = pq.read_table(target).to_pylist()
images, meta = [], []
for index, row in enumerate(rows):
    array = np.asarray(Image.open(io.BytesIO(row["image"]["bytes"])))
    assert array.shape == (256, 256) and array.dtype == np.uint8, (row["id"], array.shape, array.dtype)
    images.append(array)
    meta.append({"index": index, "id": row["id"], "c2db_id": row["id"].rsplit("_", 2)[0], "answer": row["answer"],
                 "question": row["question"]})
(ROOT / "data/train").mkdir(parents=True, exist_ok=True)
np.save(ROOT / "data/train/train_images.npy", np.stack(images))
(ROOT / "data/train/train_meta.json").write_text(json.dumps(meta))
print(len(meta), "training records", np.stack(images).shape)
