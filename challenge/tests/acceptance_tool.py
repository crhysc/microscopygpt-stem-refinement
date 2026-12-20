"""Acceptance test of the forward modeling tool on training records (HANDOFF.md section 7, item 10).

Usage: python tests/acceptance_tool.py N_RECORDS N_PROCESSES OUT_JSON
Samples records whose label cell equals the drawn cell and runs the tool on (1) the label text and
(2) the label text with a and b scaled by a common factor between 0.85 and 1.15 (and, for cells that are
not hexagonal or square, the ratio of b to a changed by up to 3 percent).
"""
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


def scaled_text(answer, fa, fb):
    lines = answer.strip().split("\n")
    a, b, c = [float(x) for x in lines[0].split()]
    lines[0] = f"{a * fa:.2f} {b * fb:.2f} {c:.2f}"
    return "\n".join(lines)


def work(i):
    record = meta[i]
    rng = np.random.default_rng([7, i])
    image = np.array(images[i])
    parsed = ft.parse_structure(record["answer"])
    a, b = parsed["lengths"][:2]
    kind = ft.restore_gamma(a, b, parsed["angles"][2])[1]
    out = {"index": i, "kind": kind, "a": a, "b": b}
    s = rng.uniform(0.85, 1.15)
    r = 1.0 if kind in ("hexagonal", "square") else rng.uniform(0.97, 1.03)
    for name, text in (("label", record["answer"]), ("scaled", scaled_text(record["answer"], s, s * r))):
        t = time.time()
        result = ft.run_tool(image, text, formula_of(record["question"]))
        f = result["fitted"]
        out[name] = None if f is None else {"a": f["a"], "b": f["b"], "gamma": f["gamma"], "real": f["real_after"],
                                            "calls": f["calls"], "seconds": time.time() - t}
    out["scale"] = [s, r]
    return out


if __name__ == "__main__":
    n, processes, target = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    same = [i for i in range(len(meta)) if relation[str(i)] == "same area, same a and b lengths"]
    sample = sorted(np.random.default_rng(11).choice(same, n, replace=False).tolist())
    with Pool(processes) as pool:
        rows = pool.map(work, sample, chunksize=1)
    json.dump(rows, open(target, "w"))
    for name in ("label", "scaled"):
        ok = [r for r in rows if r[name] is not None]
        ea = np.array([abs(round(r[name]["a"], 2) - r["a"]) for r in ok])
        eb = np.array([abs(round(r[name]["b"], 2) - r["b"]) for r in ok])
        print(f"{name}: fitted {len(ok)} of {len(rows)}; a within 0.01: {np.mean(ea <= 0.0101) * len(ok) / len(rows):.3f}; "
              f"b within 0.01: {np.mean(eb <= 0.0101) * len(ok) / len(rows):.3f}; mean |a error| {ea.mean():.4f}; "
              f"median seconds {np.median([r[name]['seconds'] for r in ok]):.1f}; mean calls {np.mean([r[name]['calls'] for r in ok]):.0f}")
        for kind in ("hexagonal", "square", "rectangular", "oblique"):
            sub = [abs(round(r[name]["a"], 2) - r["a"]) for r in ok if r["kind"] == kind]
            if sub:
                print(f"   {kind}: n {len(sub)}, a within 0.01: {np.mean(np.array(sub) <= 0.0101):.3f}, mean {np.mean(sub):.4f}")
        bad = [(r["index"], r["kind"], r["a"], round(r[name]["a"], 3), round(r[name]["real"], 3)) for r in ok
               if abs(round(r[name]["a"], 2) - r["a"]) > 0.0101]
        print("   misses:", bad[:40])
