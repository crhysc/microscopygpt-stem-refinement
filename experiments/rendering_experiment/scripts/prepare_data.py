"""Convert train.parquet into plain arrays and keep only C2DB structures whose id is in the train split.

Usage: python -I prepare_data.py TRAIN_PARQUET C2DB_ZIP OUT_DIR
The test split is never read. The C2DB file contains all materials, so it is
filtered by the train ids immediately after parsing and nothing else is kept.
"""
import sys, io, json, zipfile
import numpy as np
import pandas as pd
from PIL import Image

train_parquet, c2db_zip, out_dir = sys.argv[1:4]
df = pd.read_parquet(train_parquet)
assert len(df) == 3155 and df.id.is_unique
images = np.stack([np.array(Image.open(io.BytesIO(d["bytes"]))) for d in df.image])
assert images.shape == (3155, 256, 256) and images.dtype == np.uint8
c2db_ids = [i.rsplit("_", 2)[0] for i in df.id]
assert len(set(c2db_ids)) == len(c2db_ids)
train_set = set(c2db_ids)

with zipfile.ZipFile(c2db_zip) as z:
    names = z.namelist()
    print("zip members", names)
    raw = json.loads(z.read(names[0]))
print("c2db entries", len(raw), "keys", sorted(raw[0].keys()))
kept = {e["id"]: e["atoms"] for e in raw if e["id"] in train_set}
del raw
print("kept train structures", len(kept), "missing", len(train_set - set(kept)))

meta = [{"index": i, "id": r.id, "c2db_id": c, "answer": r.answer, "question": r.question}
        for i, (r, c) in enumerate(zip(df.itertuples(), c2db_ids))]
np.save(f"{out_dir}/train_images.npy", images)
json.dump(meta, open(f"{out_dir}/train_meta.json", "w"))
json.dump(kept, open(f"{out_dir}/train_c2db_atoms.json", "w"))
print("example atoms", json.dumps(kept[c2db_ids[0]])[:600])
