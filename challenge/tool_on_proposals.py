"""Run the forward modeling tool on a file of proposals and show what the fitted lattice alone would do to the error on a.

Usage: python tool_on_proposals.py PROPOSALS_JSONL SPLIT N_PROCESSES OUT_JSONL
Reports the mean absolute error on a of (1) the proposals, (2) the proposals with a replaced by the fitted a, and
(3) the best value among the fitted a and the a of every other cell in the report (what a perfect choice among the
listed cells would reach). The targets are used for scoring only.
"""
import json
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import forward_tool as ft
from prompts import formula_of

ROOT = Path(__file__).resolve().parents[1]


def work(job):
    image, text, formula = job
    result = ft.run_tool(image, text, formula)
    f = result["fitted"]
    return {"report": result["report"], "fitted": None if f is None else {k: f[k] for k in ("a", "b", "gamma", "real_after", "real_before")}}


if __name__ == "__main__":
    proposals, split, processes, target = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    meta = {r["id"]: r for r in json.loads((ROOT / f"data/{split}/{split}_meta.json").read_text())}
    images = np.load(ROOT / f"data/{split}/{split}_images.npy", mmap_mode="r")
    rows = [json.loads(line) for line in open(proposals)]
    with Pool(processes) as pool:
        results = pool.map(work, [(np.array(images[meta[r["id"]]["index"]]), r["answer"], formula_of(meta[r["id"]]["question"])) for r in rows], chunksize=1)
    raw, fitted, oracle, n_fit = [], [], [], 0
    with open(target, "w") as out:
        for row, result in zip(rows, results):
            truth = float(row["target"].split()[0])
            parsed = ft.parse_structure(row["answer"])
            a_raw = parsed["lengths"][0] if parsed else None
            a_fit = round(result["fitted"]["a"], 2) if result["fitted"] else a_raw
            options = [a_fit] + [float(x) for x in re.findall(r"^\d+\. .*?: a (\d+\.\d+),", result["report"], flags=re.M)]
            n_fit += result["fitted"] is not None
            if a_raw is not None:
                raw.append(abs(a_raw - truth))
                fitted.append(abs(a_fit - truth))
                oracle.append(min(abs(x - truth) for x in options))
            out.write(json.dumps({**row, **result, "a_raw": a_raw, "a_fit": a_fit, "a_true": truth}) + "\n")
    raw, fitted, oracle = np.array(raw), np.array(fitted), np.array(oracle)
    print(f"records {len(rows)}, parsed {len(raw)}, fitted by the tool {n_fit}")
    for name, e in (("proposals as written", raw), ("a replaced by the fitted a", fitted), ("best of the fitted a and the listed cells", oracle)):
        print(f"{name:45s} MAE on a {e.mean():.4f}; within 0.01: {np.mean(e <= 0.0101):.3f}; above 0.1: {int((e > 0.1).sum())}; "
              f"above 0.5: {int((e > 0.5).sum())}; sum of errors above 0.1: {e[e > 0.1].sum():.2f}")
