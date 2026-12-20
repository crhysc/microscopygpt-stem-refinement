"""Download the test split of knc6/microscopygpt-c2db-stem and unpack it next to the training files.

Writes data/download/test-00000-of-00001.parquet, data/test/test_images.npy (uint8, 352 x 256 x 256)
and data/test/test_meta.json (index, id, question, answer). The test answers are used for scoring only.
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
target = ROOT / "data/download/test-00000-of-00001.parquet"
target.parent.mkdir(parents=True, exist_ok=True)
if not target.exists():
    found = hf_hub_download("knc6/microscopygpt-c2db-stem", "data/test-00000-of-00001.parquet", repo_type="dataset")
    shutil.copy(found, target)
rows = pq.read_table(target).to_pylist()
images, meta = [], []
for index, row in enumerate(rows):
    picture = Image.open(io.BytesIO(row["image"]["bytes"]))
    array = np.asarray(picture)
    assert array.shape == (256, 256) and array.dtype == np.uint8, (row["id"], array.shape, array.dtype, picture.mode)
    images.append(array)
    meta.append({"index": index, "id": row["id"], "question": row["question"], "answer": row["answer"]})
(ROOT / "data/test").mkdir(parents=True, exist_ok=True)
np.save(ROOT / "data/test/test_images.npy", np.stack(images))
(ROOT / "data/test/test_meta.json").write_text(json.dumps(meta))
print(len(meta), "test records", np.stack(images).shape)
