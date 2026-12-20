"""Dry run of refine.py without a GPU: a stand-in for the model copies the fitted lattice of the tool's report into
its previous structure. The first proposals are training labels with a wrong lattice. This tests the loop only.

Usage: python tests/dry_run_refine.py N_RECORDS
"""
import json
import re
import sys
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import wrong_copies as wc

ROOT = Path(__file__).resolve().parents[2]
n = int(sys.argv[1])
meta = json.loads((ROOT / "data/train/train_meta.json").read_text())[:n]
first = ROOT / "data/tool_tests/dry_first.jsonl"
with open(first, "w") as f:
    for r in meta:
        kind, text = wc.make_wrong_copy(r["answer"], np.random.default_rng([3, r["index"]]), "lattice")
        f.write(json.dumps({"id": r["id"], "answer": text}) + "\n")


def generate(records, model, processor, limit, batch_size=8, progress=True):
    answers = []
    for record in records:
        previous = record["input"].split("Previous structure:\n")[1].split("\nForward simulation report:")[0]
        m = re.search(r"Fitted lattice: a ([\d.]+), b ([\d.]+), gamma ([\d.]+)", record["input"])
        lines = previous.split("\n")
        if m:
            c = lines[0].split()[2]
            lines[0] = f"{m.group(1)} {m.group(2)} {c}"
        answers.append("\n".join(lines))
    return answers


stub = types.ModuleType("vlm")
stub.load = lambda adapter: (None, None)
stub.max_new_tokens_from = lambda processor, outputs: 0
stub.generate = generate
sys.modules["vlm"] = stub
sys.argv = ["refine.py", "--adapter", "none", "--out_dir", str(ROOT / "data/tool_tests/dry_refine"), "--split", "train",
            "--limit", str(n), "--first", str(first), "--processes", "32"]
import refine
refine.main()
