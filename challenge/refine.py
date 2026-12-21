"""The refinement loop on a split of the challenge data (HANDOFF.md section 8, items 7 and 8).

Usage: python refine.py --adapter PATH --out_dir DIR [--split test] [--max_corrections 6] [--processes 16]
                        [--first FILE] [--limit N]
                        [--restart_threshold 0.93 [--samples 8] [--temperature 0.7] [--top_p 0.95] [--second_samples 8]
                         [--second_temperature 1.0] [--accept_margin 0.01] [--seed 0]]

The model writes a first proposal for each picture. Then, for each record that is not finished, the forward modeling
tool is run on the current structure, the correction prompt is built, and the model writes a new structure. A record is
finished when the new answer equals the previous one after normalizing white space. An answer that cannot be parsed is
dropped, the last answer that could be parsed is kept, and the record is finished.

DIR/round_K.jsonl holds, per record, the answer after K corrections; DIR/scores.json holds the scores per round.
The targets are used for scoring only.

With --restart_threshold the loop starts over when the tool says that a structure does not explain the image
(function run_loop_restart): for every record whose greedy first proposal cannot be read, or whose agreement after the
fit (real space) is below the threshold, the model writes further first proposals by sampling, the tool scores each,
and the proposal with the highest agreement becomes the current structure. If the best agreement is still below the
threshold, a second batch is sampled at the second temperature. A corrected answer is then accepted only if its
agreement is not lower than that of the previous structure by more than the margin; otherwise the previous structure is
kept and the record is finished. DIR/chosen.jsonl holds the answers after the choice among the first proposals, and
DIR/trace.jsonl holds, per record, every candidate with its agreement, the chosen one, and every correction.
"""
import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import forward_tool as ft
from picture import build_picture
from prompts import CORRECTION_INSTRUCTION, FIRST_INSTRUCTION, MEASURED_FIRST, correction_input, first_input, formula_of, formula_sentence
from score import score

ROOT = Path(__file__).resolve().parents[1]


def normalized(text):
    return " ".join(text.split())


def call_tool(job):
    image, text, formula = job
    result = ft.run_tool(image, text, formula)
    f = result["fitted"]
    parsed = ft.parse_structure(text)
    units = ft.formula_units(parsed["elements"], formula) if parsed is not None and formula else None
    return {"report": result["report"], "fitted": None if f is None else {k: f[k] for k in ("a", "b", "gamma", "real_after", "real_before")},
            "usable": result["usable"], "formula_units": units}


def agreement_of(result):
    """The agreement after the fit (real space) of a tool result; -1 when the structure could not be read or simulated."""
    if result is None or result["fitted"] is None:
        return -1.0
    return float(result["fitted"]["real_after"])


def load_split(split, limit=None):
    """Meta records, images and pictures of a split of the challenge data."""
    meta = json.loads((ROOT / f"data/{split}/{split}_meta.json").read_text())
    images = np.load(ROOT / f"data/{split}/{split}_images.npy")
    if limit:
        meta = meta[:limit]
    return meta, images, [build_picture(images[r["index"]]) for r in meta]


def first_inputs(meta, images, pool):
    """The first-proposal input of every record (with the lattice measured from the image alone when the switch is on)."""
    if not MEASURED_FIRST:
        return [first_input(r["question"]) for r in meta]
    texts = pool.map(ft.measured_text, [images[r["index"]] for r in meta], chunksize=4)
    return [first_input(r["question"], text) for r, text in zip(meta, texts)]


def training_outputs():
    return [r["answer"].strip() for r in json.loads((ROOT / "data/train/train_meta.json").read_text())]


def run_loop(model, processor, meta, images, pictures, pool, limit, max_corrections, batch_size, out_dir=None, first_answers=None):
    """Run the loop and return the scores per round (round 0 is the first proposal). Writes round files when out_dir is given."""
    import vlm
    targets = [r["answer"].strip() for r in meta]
    if first_answers is None:
        records = [{"instruction": FIRST_INSTRUCTION, "input": text, "image": picture}
                   for text, picture in zip(first_inputs(meta, images, pool), pictures)]
        first_answers = vlm.generate(records, model, processor, limit, batch_size, progress=False)
    # the current answer of a record is its last answer that could be parsed (None when there is none)
    current = [a.strip() if ft.parse_structure(a) is not None else None for a in first_answers]
    raw_first = [a.strip() for a in first_answers]
    finished = [c is None for c in current]
    reports = [None] * len(meta)
    scores = []

    def close_round(k):
        rows = [{"id": r["id"], "answer": current[i] if current[i] is not None else raw_first[i], "target": targets[i],
                 "finished": finished[i], "report": reports[i]} for i, r in enumerate(meta)]
        s = score(rows)
        s["round"] = k
        s["finished"] = int(sum(finished))
        scores.append(s)
        if out_dir is not None:
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            with open(Path(out_dir) / f"round_{k}.jsonl", "w") as f:
                for row in rows:
                    f.write(json.dumps(row) + "\n")
            (Path(out_dir) / "scores.json").write_text(json.dumps(scores, indent=1))
        print("ROUND", k, json.dumps(s), flush=True)

    close_round(0)
    for k in range(1, max_corrections + 1):
        active = [i for i in range(len(meta)) if not finished[i]]
        if not active:
            break
        results = pool.map(call_tool, [(images[meta[i]["index"]], current[i], formula_of(meta[i]["question"])) for i in active], chunksize=1)
        records = []
        for i, result in zip(active, results):
            reports[i] = result
            records.append({"instruction": CORRECTION_INSTRUCTION, "image": pictures[i],
                            "input": correction_input(meta[i]["question"], current[i], result["report"])})
        new = vlm.generate(records, model, processor, limit, batch_size, progress=False)
        for i, answer in zip(active, new):
            answer = answer.strip()
            if ft.parse_structure(answer) is None:
                finished[i] = True
            elif normalized(answer) == normalized(current[i]):
                finished[i] = True
            else:
                current[i] = answer
        close_round(k)
    return scores


def run_loop_restart(model, processor, meta, images, pictures, pool, limit, max_corrections, batch_size, out_dir, threshold,
                     samples=8, temperature=0.7, top_p=0.95, second_samples=8, second_temperature=1.0, accept_margin=0.01,
                     seed=0, first_answers=None):
    """The loop that starts over when the tool says that the structure does not explain the image. Returns the scores per stage."""
    import vlm
    n = len(meta)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = [r["answer"].strip() for r in meta]
    formulas = [formula_of(r["question"]) for r in meta]
    usable = [float(images[r["index"]].std()) >= ft.BLANK_STD for r in meta]  # a blank image gives no agreement to compare
    first_records = [{"instruction": FIRST_INSTRUCTION, "input": text, "image": picture}
                     for text, picture in zip(first_inputs(meta, images, pool), pictures)]
    scores = []
    t0 = time.time()

    def tool_on(indices, texts):
        """Tool results for texts of the given records; None for a text that cannot be read. Equal texts of one record are computed once."""
        keys = [(i, normalized(t)) for i, t in zip(indices, texts)]
        todo = {}
        for (i, key), t in zip(keys, texts):
            if (i, key) not in todo and ft.parse_structure(t) is not None:
                todo[(i, key)] = (images[meta[i]["index"]], t, formulas[i])
        order = list(todo)
        results = dict(zip(order, pool.map(call_tool, [todo[k] for k in order], chunksize=1)))
        return [results.get(k) for k in keys]

    def close(stage, answers, finished, extra=None):
        rows = [{"id": r["id"], "answer": answers[i], "target": targets[i], "finished": finished[i]} for i, r in enumerate(meta)]
        s = score(rows)
        s["round"] = stage
        s["finished"] = int(sum(finished))
        s["seconds"] = round(time.time() - t0, 1)
        s.update(extra or {})
        scores.append(s)
        name = f"round_{stage}.jsonl" if isinstance(stage, int) else f"{stage}.jsonl"
        with open(out_dir / name, "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        (out_dir / "scores.json").write_text(json.dumps(scores, indent=1))
        print("ROUND" if isinstance(stage, int) else "STAGE", stage, json.dumps(s), flush=True)

    # (a) greedy first proposals, (b) the tool on each
    if first_answers is None:
        first_answers = vlm.generate(first_records, model, processor, limit, batch_size, progress=False)
    raw_first = [a.strip() for a in first_answers]
    results = tool_on(list(range(n)), raw_first)
    candidates = [[{"source": "greedy", "answer": raw_first[i], "agreement": agreement_of(results[i]), "tool": results[i]}] for i in range(n)]
    close(0, raw_first, [False] * n)

    # (c) further first proposals by sampling for the records whose best agreement is below the threshold
    def best(i):
        return max(c["agreement"] for c in candidates[i])

    stages = [(temperature, samples), (second_temperature, second_samples)]
    for number, (temp, count) in enumerate(stages):
        low = [i for i in range(n) if usable[i] and best(i) < threshold]
        print(f"sampling stage {number + 1}: {len(low)} records below {threshold}, {count} samples each at temperature {temp}", flush=True)
        if not low or count <= 0:
            continue
        indices = [i for i in low for _ in range(count)]
        answers = vlm.generate([first_records[i] for i in indices], model, processor, limit, batch_size, progress=False,
                               temperature=temp, top_p=top_p, seed=seed + number)
        answers = [a.strip() for a in answers]
        results = tool_on(indices, answers)
        seen = {}
        for i, answer, result in zip(indices, answers, results):
            k = seen.get(i, 0)
            seen[i] = k + 1
            candidates[i].append({"source": f"sampled at temperature {temp}, number {k + 1}", "answer": answer,
                                  "agreement": agreement_of(result), "tool": result})

    # the candidate with the highest agreement becomes the current structure; the earliest one wins a tie
    chosen = [max(range(len(candidates[i])), key=lambda k: (candidates[i][k]["agreement"], -k)) for i in range(n)]
    current = [candidates[i][chosen[i]]["answer"] for i in range(n)]
    current_tool = [candidates[i][chosen[i]]["tool"] for i in range(n)]
    finished = [tool is None for tool in current_tool]  # nothing could be read: the greedy text stays as the answer
    corrections = [[] for _ in range(n)]
    close("chosen", current, finished, {"sampled_records": int(sum(len(c) > 1 for c in candidates)),
                                        "changed_by_choice": int(sum(k > 0 for k in chosen))})

    # (d) corrections, (e) accepted only when the agreement does not fall by more than the margin
    for k in range(1, max_corrections + 1):
        active = [i for i in range(n) if not finished[i]]
        if not active:
            break
        records = [{"instruction": CORRECTION_INSTRUCTION, "image": pictures[i],
                    "input": correction_input(meta[i]["question"], current[i], current_tool[i]["report"])} for i in active]
        new = [a.strip() for a in vlm.generate(records, model, processor, limit, batch_size, progress=False)]
        changed = [(i, a) for i, a in zip(active, new) if ft.parse_structure(a) is not None and normalized(a) != normalized(current[i])]
        results = tool_on([i for i, _ in changed], [a for _, a in changed])
        new_tool = {i: result for (i, _), result in zip(changed, results)}
        for i, answer in zip(active, new):
            entry = {"round": k, "answer": answer}
            if ft.parse_structure(answer) is None:
                entry["outcome"] = "could not be read"
                finished[i] = True
            elif normalized(answer) == normalized(current[i]):
                entry["outcome"] = "repeated"
                finished[i] = True
            else:
                entry["agreement"] = agreement_of(new_tool[i])
                before = agreement_of(current_tool[i])
                if accept_margin is None or not usable[i] or entry["agreement"] >= before - accept_margin:
                    entry["outcome"] = "accepted"
                    current[i], current_tool[i] = answer, new_tool[i]
                else:
                    entry["outcome"] = "rejected"
                    finished[i] = True
            corrections[i].append(entry)
        close(k, current, finished)

    with open(out_dir / "trace.jsonl", "w") as f:
        for i, r in enumerate(meta):
            f.write(json.dumps({"id": r["id"], "target": targets[i], "usable": usable[i], "chosen": chosen[i],
                                "candidates": candidates[i], "corrections": corrections[i], "final": current[i]}) + "\n")
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--max_corrections", type=int, default=6)
    parser.add_argument("--processes", type=int, default=16)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--first", default=None, help="JSON lines file of first proposals (id, answer) to start from")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--restart_threshold", type=float, default=None,
                        help="start over with sampled first proposals when the agreement after the fit is below this value")
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--second_samples", type=int, default=8)
    parser.add_argument("--second_temperature", type=float, default=1.0)
    parser.add_argument("--accept_margin", type=float, default=0.01,
                        help="with --restart_threshold: a correction may lower the agreement by at most this much; negative for no test")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    pool = Pool(args.processes)  # started before the model is loaded, so that the workers stay small
    meta, images, pictures = load_split(args.split, args.limit)
    import vlm
    model, processor = vlm.load(args.adapter)
    limit = vlm.max_new_tokens_from(processor, training_outputs())
    first = None
    if args.first:
        known = {row["id"]: row["answer"] for row in map(json.loads, open(args.first))}
        first = [known[r["id"]] for r in meta]
    if args.restart_threshold is None:
        run_loop(model, processor, meta, images, pictures, pool, limit, args.max_corrections, args.batch_size, args.out_dir, first)
    else:
        run_loop_restart(model, processor, meta, images, pictures, pool, limit, args.max_corrections, args.batch_size, args.out_dir,
                         args.restart_threshold, args.samples, args.temperature, args.top_p, args.second_samples,
                         args.second_temperature, None if args.accept_margin < 0 else args.accept_margin, args.seed, first)
    pool.close()


if __name__ == "__main__":
    main()
