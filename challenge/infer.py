"""Generate the raw answers of a fine-tuned adapter for one split of a dataset folder and write them as JSON lines.

Each line holds id, answer (the model's raw text) and target (the dataset output, for scoring only).
The limit on generated tokens comes from the training outputs only.
"""
import argparse
import json

from datasets import load_from_disk

import vlm

parser = argparse.ArgumentParser()
parser.add_argument("--adapter", required=True)
parser.add_argument("--dataset", required=True)
parser.add_argument("--split", default="test")
parser.add_argument("--out", required=True)
parser.add_argument("--batch_size", type=int, default=8)
parser.add_argument("--limit", type=int, default=None)
args = parser.parse_args()

dataset = load_from_disk(args.dataset)
records = list(dataset[args.split])
if args.limit:
    records = records[:args.limit]
model, processor = vlm.load(args.adapter)
limit = vlm.max_new_tokens_from(processor, dataset["train"]["output"])
print("max_new_tokens", limit, flush=True)
answers = vlm.generate(records, model, processor, limit, args.batch_size)
with open(args.out, "w") as f:
    for record, answer in zip(records, answers):
        f.write(json.dumps({"id": record["id"], "answer": answer, "target": record["output"]}) + "\n")
print("wrote", args.out)
