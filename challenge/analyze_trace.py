"""Analyze the trace of the loop of strategy A (refine.py --restart_threshold): where the error on a sits.

Usage: python analyze_trace.py TRACE_JSONL [TRACE_JSONL ...]
For each trace: the sum of the errors on a of the final answers, split by the agreement of the chosen first proposal;
what the choice among the first proposals would give with other thresholds and fewer samples (judged by the a that the
tool fits to the chosen proposal and by the best a among the fitted a and the cells listed in its report, which need no
further generation); and the records with the largest final errors. The targets are used for scoring only.
"""
import json
import re
import sys

import numpy as np


def first_number(text):
    try:
        return float(text.split()[0])
    except Exception:
        return None


def error(text, target):
    a = first_number(text)
    return None if a is None else abs(a - first_number(target))


def fitted_options(candidate):
    """The a the tool fitted to a candidate and the a of every cell listed in its report."""
    tool = candidate["tool"]
    if tool is None or tool["fitted"] is None:
        return None, []
    fit = round(tool["fitted"]["a"], 2)
    listed = [float(x) for x in re.findall(r"^\d+\. .*?: a (\d+\.\d+),", tool["report"], flags=re.M)]
    return fit, [fit] + listed


def choose(candidates, threshold, samples_first, samples_second):
    """The index the loop would choose with this threshold and these numbers of samples (the candidates are in the order of the loop)."""
    greedy = candidates[0]
    pool = [0]
    if greedy["agreement"] < threshold:
        first = [k for k, c in enumerate(candidates) if "temperature 0.7" in c["source"]][:samples_first]
        pool += first
        if max(candidates[k]["agreement"] for k in pool) < threshold:
            pool += [k for k, c in enumerate(candidates) if "temperature 1.0" in c["source"]][:samples_second]
    return max(pool, key=lambda k: (candidates[k]["agreement"], -k))


for path in sys.argv[1:]:
    rows = [json.loads(line) for line in open(path)]
    n = len(rows)
    final = np.array([error(r["final"], r["target"]) if error(r["final"], r["target"]) is not None else np.nan for r in rows])
    agreement = np.array([r["candidates"][r["chosen"]]["agreement"] for r in rows])
    print(f"=== {path}: {n} records, final MAE on a {np.nanmean(final):.4f}, sum of errors {np.nansum(final):.2f}")
    for lo, hi in ((-2, 0.6), (0.6, 0.8), (0.8, 0.9), (0.9, 0.93), (0.93, 0.95), (0.95, 2)):
        k = (agreement >= lo) & (agreement < hi)
        if k.sum():
            print(f"  agreement of the chosen first proposal {lo:5.2f} to {hi:4.2f}: {int(k.sum()):3d} records, sum of final errors {np.nansum(final[k]):6.2f}, "
                  f"errors above 0.1: {int((final[k] > 0.1).sum())}")
    outcomes = {}
    for r in rows:
        for c in r["corrections"]:
            outcomes[(c["round"], c["outcome"])] = outcomes.get((c["round"], c["outcome"]), 0) + 1
    print("  corrections:", ", ".join(f"round {k[0]} {k[1]} {v}" for k, v in sorted(outcomes.items())))
    print("  choice among the first proposals with other settings (threshold, samples at 0.7, samples at 1.0): "
          "sum of errors of the fitted a / of the best a among the fitted a and the listed cells / records sampled")
    most_first = max(sum("temperature 0.7" in c["source"] for c in r["candidates"]) for r in rows)
    most_second = max(sum("temperature 1.0" in c["source"] for c in r["candidates"]) for r in rows)
    for threshold in (0.0, 0.85, 0.9, 0.93, 0.95):
        for s1, s2 in ((most_first, most_second), (most_first, 0), (max(most_first // 2, 1), 0)):
            fit_sum, best_sum, sampled = 0.0, 0.0, 0
            for r in rows:
                if r["candidates"][0]["agreement"] < threshold and len(r["candidates"]) == 1 and r["usable"]:
                    sampled = -10 ** 6  # this trace holds no samples for a record that this threshold would sample
                k = choose(r["candidates"], threshold, s1, s2)
                sampled += r["candidates"][0]["agreement"] < threshold
                truth = first_number(r["target"])
                fit, options = fitted_options(r["candidates"][k])
                written = first_number(r["candidates"][k]["answer"])
                if fit is None:
                    fit, options = written, [written]
                if fit is None:
                    continue
                fit_sum += abs(fit - truth)
                best_sum += min(abs(x - truth) for x in options)
            if sampled >= 0:
                print(f"    {threshold:4.2f}, {s1:2d}, {s2:2d}: {fit_sum:6.2f} / {best_sum:6.2f} / {sampled}")
    worst = sorted(range(n), key=lambda i: -np.nan_to_num(final[i]))[:25]
    print("  largest final errors (id, error, target a, final a, agreement of the chosen proposal, number of candidates, chosen, outcomes):")
    for i in worst:
        r = rows[i]
        print(f"    {r['id'][:28]:28s} {final[i]:5.2f}  {first_number(r['target']):5.2f} {first_number(r['final'])}  {agreement[i]:6.3f}  {len(r['candidates']):2d}  "
              f"{r['candidates'][r['chosen']]['source'][:30]:30s} {[c['outcome'] for c in r['corrections']]}")
