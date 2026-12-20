"""Write the text of the lattice measured from the image alone for every image of a split (strategy C).

Usage: python build_measured_texts.py SPLIT N_PROCESSES
Writes data/measure/measured_SPLIT.json: a list of texts in the order of data/SPLIT/SPLIT_images.npy. The text is a
deterministic function of the image alone (forward_tool.measured_text).
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import forward_tool as ft

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    split, processes = sys.argv[1], int(sys.argv[2])
    images = np.load(ROOT / f"data/{split}/{split}_images.npy")
    with Pool(processes) as pool:
        texts = pool.map(ft.measured_text, list(images), chunksize=8)
    (ROOT / "data/measure").mkdir(parents=True, exist_ok=True)
    (ROOT / f"data/measure/measured_{split}.json").write_text(json.dumps(texts))
    none = sum(t.startswith("No lattice") for t in texts)
    low = sum("This agreement is low" in t for t in texts)
    print(f"{split}: {len(texts)} images, no lattice measured for {none}, low agreement for {low}")
