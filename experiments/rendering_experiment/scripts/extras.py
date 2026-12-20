"""Two additions: (1) breakdown of the render-from-answer-text test; (2) for rectangular cells, whether the a/b swap between label and slab follows a simple rule."""
import sys, json, glob, collections
import numpy as np
sys.path.insert(0, sys.argv[1])
out = sys.argv[2]
from jarvis.core.atoms import Atoms
from jarvis.analysis.structure.spacegroup import Spacegroup3D
rows = []
for f in sorted(glob.glob(f"{out}/stage2_worker*.json")): rows += json.load(open(f))
s1 = {r["index"]: r for r in json.load(open(f"{out}/stage1.json"))}
rel = json.load(open(f"{out}/cell_relation.json"))
print("=== render from answer text, by label angle triple ===")
by = collections.defaultdict(list)
for r in rows:
    ft = r.get("from_text")
    if ft is None: continue
    key = tuple(s1[r["index"]]["label_angles"])
    sc = ft.get("score")
    by[key].append(("error" if "error" in ft else "blank" if sc is None else "ok", sc, ft.get("surf_natoms"), r.get("surf_natoms")))
for key, v in sorted(by.items(), key=lambda kv: -len(kv[1])):
    okv = [x for x in v if x[0] == "ok"]
    z = np.array([x[1]["ncc0"] for x in okv]); sh = np.array([x[1]["ncc_shift"] for x in okv])
    print(key, "n", len(v), "errors", sum(x[0] == "error" for x in v), "| zero-shift ncc > 0.9:", int((z > 0.9).sum()), "| shift-optimized ncc > 0.95:", int((sh > 0.95).sum()), "| median shift-optimized ncc", np.round(np.median(sh), 4) if len(sh) else None,
          "| slab atom count differs from full-precision slab:", sum(x[2] != x[3] for x in okv))
print("error records:", [(r["id"], s1[r["index"]]["label_angles"], rel[str(r["index"])]) for r in rows if r.get("from_text") and "error" in r["from_text"]])

print("\n=== rectangular label cells with the same area as the slab cell: is the a/b swap predictable? ===")
atoms_d = json.load(open(f"{out}/train_c2db_atoms.json")); meta = json.load(open(f"{out}/train_meta.json"))
tab = collections.defaultdict(lambda: [0, 0]); longer = [0, 0, 0, 0]
recs = [r for r in s1.values() if r["lattice_type"] == "rectangular" and rel[str(r["index"])] in ("same area, same a and b lengths", "same area, a and b swapped")]
for r in recs:
    swapped = rel[str(r["index"])] == "same area, a and b swapped"
    atoms = Atoms.from_dict(atoms_d[meta[r["index"]]["c2db_id"]])
    spg = Spacegroup3D(atoms)
    tab[(spg.space_group_number, spg.space_group_symbol)][int(swapped)] += 1
    a_long = r["label_abc"][0] > r["label_abc"][1]; s_long = r["surf_abc"][0] > r["surf_abc"][1]
    longer[2 * int(a_long) + int(s_long)] += 1
print("records", len(recs), "swapped", sum(v[1] for v in tab.values()))
print("counts [label a shorter & slab a shorter, label a shorter & slab a longer, label a longer & slab a shorter, label a longer & slab a longer]:", longer)
pure = sum(max(v) for v in tab.values())
print("if one predicts the majority outcome per space group, the swap is predicted correctly for", pure, "of", len(recs))
for k, v in sorted(tab.items(), key=lambda kv: -sum(kv[1])): print("   space group", k, "not swapped", v[0], "swapped", v[1])
