"""Write the seven benchmark files of a contribution from a JSON lines file of final answers.

Usage: python make_submission.py ANSWERS_JSONL OUT_FOLDER
Each line of ANSWERS_JSONL holds id and answer (the model's text). The targets come from the benchmark files of
jarvis_leaderboard (develop branch) in data/leaderboard/. Every prediction comes from ANSWERS_JSONL alone. A record whose
answer cannot be parsed takes a plain default cell, so that every id has a prediction, and its id is printed. A third
argument (the fallback file of earlier versions) is accepted and ignored.
"""
import json
import math
import os
import sys
import zipfile
from pathlib import Path

import numpy as np

import forward_tool as ft

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["a", "b", "c", "alpha", "beta", "gamma"]
DEFAULT = "3.80 3.80 18.00\n90 90 90\nH 0.000 0.000 0.500. The miller index is (0 0 1)."


def benchmark(name):
    # the folder jarvis_leaderboard/benchmarks/AI/AtomGen of a checkout, when STEM_BENCHMARK_DIR names it
    folder = Path(os.environ.get("STEM_BENCHMARK_DIR", ROOT / "data/leaderboard"))
    archive = zipfile.ZipFile(folder / f"{name}.json.zip")
    return json.loads(archive.read(archive.namelist()[0]))["test"]


def number(x):
    return str(round(float(x), 5) + 0.0)


def poscar_line(parsed):
    """The POSCAR text on one line, in the form of the benchmark's targets (line breaks written as backslash and n)."""
    a, b, c = parsed["lengths"]
    al, be, ga = [math.radians(x) for x in parsed["angles"]]
    cx = c * math.cos(be)
    cy = c * (math.cos(al) - math.cos(be) * math.cos(ga)) / math.sin(ga)
    rows = [[a, 0.0, 0.0], [b * math.cos(ga), b * math.sin(ga), 0.0], [cx, cy, math.sqrt(max(c * c - cx * cx - cy * cy, 0.0))]]
    order = []
    for element in parsed["elements"]:
        if element not in order:
            order.append(element)
    lines = ["System", "1.0"] + [" ".join(number(x) for x in row) for row in rows]
    lines.append(" ".join(order) + " ")
    lines.append(" ".join(str(parsed["elements"].count(e)) for e in order) + " ")
    lines.append("direct")
    for element in order:
        for e, f in zip(parsed["elements"], parsed["frac"]):
            if e == element:
                lines.append(" ".join(number(x) for x in f) + " " + e)
    return "\\n".join(lines) + "\\n"


def write_zip(folder, name, rows):
    text = "id,target,prediction\n" + "".join(f"{i},{t},{p}\n" for i, t, p in rows)
    with zipfile.ZipFile(folder / f"{name}.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(name, text)


if __name__ == "__main__":
    answers = {row["id"]: row["answer"] for row in map(json.loads, open(sys.argv[1]))}
    folder = Path(sys.argv[2])
    folder.mkdir(parents=True, exist_ok=True)
    targets = {name: benchmark(f"c2db_stem_{name}") for name in NAMES}
    structures = benchmark("c2db_stem")
    parsed, replaced = {}, []
    for i in structures:
        p = ft.parse_structure(answers.get(i, ""))
        if p is None:
            replaced.append(i)
            p = ft.parse_structure(DEFAULT)
        parsed[i] = p
    write_zip(folder, "AI-AtomGen-stem-c2db-test-rmse.csv", [(i, structures[i], poscar_line(parsed[i])) for i in structures])
    for k, name in enumerate(NAMES):
        values = {i: (parsed[i]["lengths"] + parsed[i]["angles"])[k] for i in structures}
        write_zip(folder, f"AI-AtomGen-stem_{name}-c2db-test-mae.csv", [(i, targets[name][i], round(values[i], 4)) for i in structures])
        errors = np.array([abs(values[i] - targets[name][i]) for i in structures])
        print(f"{name}: MAE {errors.mean():.4f}")
    print("records", len(structures), "answers replaced by the default cell because they could not be parsed:", len(replaced), replaced)
