"""Does the same greedy generation give the same answers twice? (strategy A, item 4)

Usage: python tests/determinism.py ADAPTER N_RECORDS OUT_JSON [BATCH_SIZE]
The first proposals of the first N test records are generated twice in one process, and once more with another batch
size; the answers are written to OUT_JSON so that two jobs can be compared as well.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import refine
import vlm
from prompts import FIRST_INSTRUCTION, formula_sentence

adapter, n, target = sys.argv[1], int(sys.argv[2]), sys.argv[3]
batch = int(sys.argv[4]) if len(sys.argv) > 4 else 16
meta, images, pictures = refine.load_split("test", n)
model, processor = vlm.load(adapter)
limit = vlm.max_new_tokens_from(processor, refine.training_outputs())
records = [{"instruction": FIRST_INSTRUCTION, "input": formula_sentence(r["question"]), "image": picture} for r, picture in zip(meta, pictures)]
first = vlm.generate(records, model, processor, limit, batch, progress=False)
second = vlm.generate(records, model, processor, limit, batch, progress=False)
other = vlm.generate(records, model, processor, limit, batch // 2, progress=False)
print("identical answers, the same process and the same batch size:", sum(a == b for a, b in zip(first, second)), "of", n, flush=True)
print("identical answers, the same process and half the batch size:", sum(a == b for a, b in zip(first, other)), "of", n, flush=True)
json.dump({"ids": [r["id"] for r in meta], "first": first, "second": second, "half_batch": other}, open(target, "w"))
