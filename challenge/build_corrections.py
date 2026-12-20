"""Make the wrong copies of the training labels and run the forward modeling tool on each against the real image.

Usage: python build_corrections.py N_PROCESSES
Writes data/mixed/corrections.jsonl: one line per correction example with index, id, pass, slot, kind, previous
(the wrong copy), report (the tool's report) and the fitted numbers.

Passes 0 and 1 cover all 3,155 training records. Passes 2 to 5 cover only the records that are repeated three times:
those whose relation in cell_relation.json is neither "same area, same a and b lengths" nor "same area, a and b swapped",
and those whose lattice_type in stage1.json is oblique.
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import forward_tool as ft
import wrong_copies as wc
from prompts import formula_of

ROOT = Path(__file__).resolve().parents[1]
meta = json.loads((ROOT / "data/train/train_meta.json").read_text())
relation = json.loads((ROOT / "experiments/rendering_experiment/out/cell_relation.json").read_text())
stage1 = json.loads((ROOT / "experiments/rendering_experiment/out/stage1.json").read_text())
images = np.load(ROOT / "data/train/train_images.npy", mmap_mode="r")
SLOTS = 3


def repeated(i):
    return relation[str(i)] not in ("same area, same a and b lengths", "same area, a and b swapped") or stage1[i].get("lattice_type") == "oblique"


def work(job):
    i, p = job
    record = meta[i]
    image = np.array(images[i])
    rows = []
    for slot in range(SLOTS):
        rng = np.random.default_rng([20261220, p, i, slot])
        kind, text = wc.make_wrong_copy(record["answer"], rng)
        result = ft.run_tool(image, text, formula_of(record["question"]))
        f = result["fitted"]
        rows.append({"index": i, "id": record["id"], "pass": p, "slot": slot, "kind": kind, "previous": text, "report": result["report"],
                     "fitted": None if f is None else {k: f[k] for k in ("a", "b", "gamma", "real_after", "real_before")}})
    return rows


if __name__ == "__main__":
    processes = int(sys.argv[1])
    jobs = [(i, p) for p in range(2) for i in range(len(meta))] + [(i, p) for p in range(2, 6) for i in range(len(meta)) if repeated(i)]
    print(len(jobs), "jobs,", sum(repeated(i) for i in range(len(meta))), "records are repeated three times", flush=True)
    (ROOT / "data/mixed").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with Pool(processes) as pool, open(ROOT / "data/mixed/corrections.jsonl", "w") as out:
        for n, rows in enumerate(pool.imap(work, jobs, chunksize=4)):
            for row in rows:
                out.write(json.dumps(row) + "\n")
            if (n + 1) % 500 == 0:
                print(n + 1, "of", len(jobs), round(time.time() - t0), "s", flush=True)
    print("done", round(time.time() - t0), "s")
