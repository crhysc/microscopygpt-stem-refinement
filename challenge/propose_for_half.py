"""Strategy B: an adapter trained on one half of the training records writes first proposals for the other half.

Usage: python propose_for_half.py --adapter PATH --half K --out FILE [--shard I --shards N] [--samples 2]
                                  [--temperature 0.7] [--batch_size 16] [--processes 16] [--limit N]
K is the half the adapter was TRAINED on; the proposals are written for the records of the other half, so that no adapter
proposes for a record it trained on. For every record there is one greedy proposal and `samples` sampled ones. The
forward modeling tool is run on every proposal that can be read, against the real training image, and FILE gets one
line per proposal with the fields that build_mixed_dataset.py reads from an extra file (index, id, kind, previous,
report, fitted). Proposals with low agreement are kept too: the target of a correction example is always the label.
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import forward_tool as ft
from picture import build_picture
from prompts import FIRST_INSTRUCTION, first_input, formula_of
from refine import call_tool, normalized, training_outputs

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--half", type=int, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--processes", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    pool = Pool(args.processes)  # started before the model is loaded, so that the workers stay small
    meta = json.loads((ROOT / "data/train/train_meta.json").read_text())
    images = np.load(ROOT / "data/train/train_images.npy", mmap_mode="r")
    halves = json.loads((ROOT / "data/halves.json").read_text())
    measured = json.loads((ROOT / "data/measure/measured_train.json").read_text()) if ft.MEASURED else [None] * len(meta)
    indices = halves[1 - args.half][args.shard::args.shards]
    if args.limit:
        indices = indices[:args.limit]
    records = [{"instruction": FIRST_INSTRUCTION, "input": first_input(meta[i]["question"], measured[i]),
                "image": build_picture(np.array(images[i]))} for i in indices]
    import vlm
    model, processor = vlm.load(args.adapter)
    limit = vlm.max_new_tokens_from(processor, training_outputs())
    proposals = [("own proposal, greedy", vlm.generate(records, model, processor, limit, args.batch_size, progress=False))]
    for k in range(args.samples):
        proposals.append((f"own proposal, sampled at temperature {args.temperature}",
                          vlm.generate(records, model, processor, limit, args.batch_size, progress=False,
                                       temperature=args.temperature, seed=1000 * args.shard + k + 1)))
        print("sampled set", k + 1, "done", flush=True)
    jobs, rows, unread = [], [], 0
    for n, i in enumerate(indices):
        seen = set()
        for kind, answers in proposals:
            text = answers[n].strip()
            if ft.parse_structure(text) is None:
                unread += 1
                continue
            if normalized(text) in seen:  # the same text twice for one record is kept once
                continue
            seen.add(normalized(text))
            jobs.append((np.array(images[i]), text, formula_of(meta[i]["question"])))
            rows.append({"index": i, "id": meta[i]["id"], "kind": kind, "previous": text})
    results = pool.map(call_tool, jobs, chunksize=1)
    exact = 0
    with open(args.out, "w") as out:
        for row, result in zip(rows, results):
            row["report"], row["fitted"] = result["report"], result["fitted"]
            exact += normalized(row["previous"]) == normalized(meta[row["index"]]["answer"])
            out.write(json.dumps(row) + "\n")
    errors = [abs(ft.parse_structure(r["previous"])["lengths"][0] - ft.parse_structure(meta[r["index"]]["answer"])["lengths"][0]) for r in rows]
    print(f"records {len(indices)}, proposals written {len(rows)}, proposals that could not be read {unread}, equal to the label {exact}, "
          f"MAE on a of the written proposals {np.mean(errors):.4f}, share within 0.01 {np.mean(np.array(errors) <= 0.0101):.3f}", flush=True)
    pool.close()


if __name__ == "__main__":
    main()
