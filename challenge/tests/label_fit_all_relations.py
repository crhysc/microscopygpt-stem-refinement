"""Run the tool on the label text of a random sample of training records of every kind of cell relation.

Usage: python tests/label_fit_all_relations.py N_RECORDS N_PROCESSES OUT_JSON
"""
import collections
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import forward_tool as ft
from prompts import formula_of

ROOT = Path(__file__).resolve().parents[2]
meta = json.loads((ROOT / "data/train/train_meta.json").read_text())
relation = json.loads((ROOT / "experiments/rendering_experiment/out/cell_relation.json").read_text())
images = np.load(ROOT / "data/train/train_images.npy", mmap_mode="r")


def work(i):
    record = meta[i]
    parsed = ft.parse_structure(record["answer"])
    a, b = parsed["lengths"][:2]
    t = time.time()
    result = ft.run_tool(np.array(images[i]), record["answer"], formula_of(record["question"]))
    f = result["fitted"]
    return {"index": i, "relation": relation[str(i)], "kind": ft.restore_gamma(a, b, parsed["angles"][2])[1], "a": a, "b": b,
            "usable": result["usable"], "seconds": time.time() - t,
            "fit": None if f is None else {k: f[k] for k in ("a", "b", "gamma", "real_after", "real_before", "calls", "all_free")}}


if __name__ == "__main__":
    n, processes, target = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    sample = sorted(np.random.default_rng(5).choice(len(meta), n, replace=False).tolist())
    with Pool(processes) as pool:
        rows = pool.map(work, sample, chunksize=1)
    json.dump(rows, open(target, "w"))
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r["relation"]].append(r)
        groups["kind: " + r["kind"]].append(r)
        groups["ALL"].append(r)
    for name, group in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        fitted = [r for r in group if r["fit"]]
        ea = np.array([abs(round(r["fit"]["a"], 2) - r["a"]) for r in fitted])
        low = sum(r["fit"]["real_after"] < 0.9 for r in fitted)
        print(f"{name:55s} n {len(group):4d} fitted {len(fitted):4d} a within 0.01: {np.mean(ea <= 0.0101) if len(ea) else float('nan'):.3f} "
              f"mean |a error| {ea.mean() if len(ea) else float('nan'):.4f} correlation below 0.9: {low}")
    bad = [(r["index"], r["relation"][:28], r["kind"], r["a"], r["b"], round(r["fit"]["a"], 3), round(r["fit"]["b"], 3), round(r["fit"]["real_after"], 3))
           for r in rows if r["fit"] and abs(round(r["fit"]["a"], 2) - r["a"]) > 0.0101]
    for row in bad:
        print(row)
    print("median seconds", np.median([r["seconds"] for r in rows]))
