"""Score raw answers: the mean absolute error on lattice parameter a and on the other lattice values."""
import json
import sys

import numpy as np


def lattice_numbers(text):
    """The six lattice numbers at the start of an answer, or None when they cannot be read."""
    try:
        lines = text.strip().split("\n")
        first = lines[0].split()
        if len(first) == 6:  # the lengths and the angles were written on one line
            return [float(x) for x in first]
        lengths = [float(x) for x in first]
        angles = [float(x) for x in lines[1].split()]
        if len(lengths) != 3 or len(angles) != 3:
            return None
        return lengths + angles
    except Exception:
        return None


def score(rows):
    """rows: dicts with answer and target. Unreadable answers are reported and counted with the mean of the readable ones."""
    names = ["a", "b", "c", "alpha", "beta", "gamma"]
    errors, unreadable = [], 0
    for row in rows:
        p, t = lattice_numbers(row["answer"]), lattice_numbers(row["target"])
        if p is None:
            unreadable += 1
            continue
        errors.append([abs(x - y) for x, y in zip(p, t)])
    errors = np.array(errors)
    out = {name: float(errors[:, k].mean()) for k, name in enumerate(names)}
    out["unreadable"] = unreadable
    out["n"] = len(rows)
    ea = errors[:, 0]
    out["a_within_0.01"] = float((ea <= 0.0101).mean())
    out["a_above_0.1"] = int((ea > 0.1).sum())
    out["a_above_0.5"] = int((ea > 0.5).sum())
    out["a_sum_above_0.1"] = float(ea[ea > 0.1].sum())
    return out


if __name__ == "__main__":
    rows = [json.loads(line) for line in open(sys.argv[1])]
    print(json.dumps(score(rows), indent=1))
