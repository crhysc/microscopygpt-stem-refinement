"""Acceptance test of the lattice measured from the image alone (forward_tool.measure_lattice) on training records.

Usage: python tests/acceptance_measure.py N_RECORDS N_PROCESSES OUT_JSON   (N_RECORDS 0 means every usable record)
A record is usable when its image is not blank and it is not viewed edge-on. The test asks whether the label's a is
within 0.01 angstrom of the a of the measured cell or of one of the listed other cells.
"""
import json
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import forward_tool as ft

import os
for name in ("MEASURE_BORDER", "MEASURE_PEAK_MARGIN", "MEASURE_SUBLATTICE_GAP", "MEASURE_MIN_AREA", "MEASURE_GAP_BY_MAX", "MEASURE_TAPER", "MEASURE_SCALE", "MEASURE_INDEX_4"):  # settings can be tried from the environment
    if name in os.environ:
        setattr(ft, name, type(getattr(ft, name))(os.environ[name]))
ROOT = Path(__file__).resolve().parents[2]
meta = json.loads((ROOT / "data/train/train_meta.json").read_text())
relation = json.loads((ROOT / "experiments/rendering_experiment/out/cell_relation.json").read_text())
stage1 = json.loads((ROOT / "experiments/rendering_experiment/out/stage1.json").read_text())
images = np.load(ROOT / "data/train/train_images.npy", mmap_mode="r")


def work(i):
    parsed = ft.parse_structure(meta[i]["answer"])
    t = time.time()
    m = ft.measure_lattice(np.array(images[i]))
    out = {"index": i, "label": parsed["lengths"][:2] + [parsed["angles"][2]], "relation": relation[str(i)],
           "lattice_type": stage1[i]["lattice_type"], "seconds": time.time() - t, "measured": None}
    if m is not None:
        out["measured"] = {k: m[k] for k in ("a", "b", "gamma", "quality", "top", "points")}
        out["cells"] = [[name, a, b, g] for name, a, b, g in m["cells"]]
    return out


if __name__ == "__main__":
    n, processes, target = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    usable = [i for i in range(len(meta)) if not stage1[i]["render_constant"] and relation[str(i)] != "edge-on"
              and stage1[i]["data_std"] >= ft.BLANK_STD]
    sample = usable if n == 0 else sorted(np.random.default_rng(23).choice(usable, n, replace=False).tolist())
    with Pool(processes) as pool:
        rows = pool.map(work, sample, chunksize=4)
    json.dump(rows, open(target, "w"))
    hit_main, hit_any, none = 0, 0, 0
    by_relation, by_size = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    for row in rows:
        la = row["label"][0]
        ok_main = ok_any = False
        if row["measured"] is None:
            none += 1
        else:
            ok_main = abs(row["measured"]["a"] - la) <= 0.0101
            ok_any = ok_main or any(abs(c[1] - la) <= 0.0101 for c in row["cells"])
        row["ok"] = ok_any
        hit_main += ok_main
        hit_any += ok_any
        size = "a below 4" if la < 4 else "a 4 to 6" if la < 6 else "a 6 to 8" if la < 8 else "a 8 or more"
        for table, key in ((by_relation, row["relation"]), (by_size, size)):
            table[key][0] += ok_any
            table[key][1] += 1
    total = len(rows)
    same = [r for r in rows if r["measured"] and r["relation"] == "same area, same a and b lengths" and r["lattice_type"] in ("hexagonal", "square")]
    errors = np.array([min(abs(r["measured"]["a"] - r["label"][0]), abs(r["measured"]["b"] - r["label"][0])) for r in same])
    print(f"hexagonal and square records with the label's cell equal to the drawn cell: {len(same)}; measured a or b within 0.01 of the label's a "
          f"{(errors <= 0.0101).mean():.3f}; median error {np.median(errors):.4f}")
    near = np.array([min(abs(c - r["label"][0]) for c in [r["measured"]["a"]] + [x[1] for x in r["cells"]]) for r in rows if r["measured"]])
    near = near[near < 0.06]
    print(f"records with a listed a within 0.06 of the label's a: {len(near)}; of these within 0.005: {(near <= 0.0051).mean():.3f}, "
          f"within 0.01: {(near <= 0.0101).mean():.3f}, within 0.02: {(near <= 0.0201).mean():.3f}")
    print(f"records {total}; no lattice measured {none}; label a within 0.01 of the measured a {hit_main / total:.3f}; "
          f"within 0.01 of the measured a or of a listed cell {hit_any / total:.3f}; "
          f"seconds per call: median {np.median([r['seconds'] for r in rows]):.2f}, highest {max(r['seconds'] for r in rows):.2f}")
    for table in (by_relation, by_size):
        for key, (ok, count) in sorted(table.items(), key=lambda kv: -kv[1][1]):
            print(f"  {key}: {ok} of {count} ({ok / count:.3f})")
    print("records that fail (index, relation, lattice type, label a b gamma, measured a b gamma, quality, highest peak, points, label a over measured a and b):")
    for row in rows:
        if not row["ok"]:
            m = row["measured"]
            text = "no lattice measured" if m is None else (
                f"measured {m['a']:.3f} {m['b']:.3f} {m['gamma']:.1f}, quality {m['quality']:.3f}, peak {m['top']:.3f}, points {m['points']}, "
                f"ratios {row['label'][0] / m['a']:.4f} {row['label'][0] / m['b']:.4f}")
            print(f"  {row['index']}, {row['relation']}, {row['lattice_type']}, label {row['label']}, {text}")
