"""Part C: relation between the label cell (original C2DB cell) and the slab cell used for rendering. Writes cell_relation.json.

Usage: python classify_cell_relation.py OUT_DIR
"""
import sys, json, collections
import numpy as np
out = sys.argv[1]
ok = json.load(open(f"{out}/stage1.json"))
n = len(ok)
def rel(r):
    if not r["matched"]: return "edge-on"
    det = abs(r["detM"]); la, lb = r["label_abc"][:2]; sa, sb = r["surf_abc"][:2]
    if abs(det - 1) < 0.03:
        if abs(sa - la) <= 0.0101 and abs(sb - lb) <= 0.0101: return "same area, same a and b lengths"
        if abs(sa - lb) <= 0.0101 and abs(sb - la) <= 0.0101: return "same area, a and b swapped"
        if abs(sa - la) <= 0.05 and abs(sb - lb) <= 0.05: return "same area, lengths differ by 0.01 to 0.05 (symmetrized)"
        if abs(sa - lb) <= 0.05 and abs(sb - la) <= 0.05: return "same area, swapped and lengths differ by 0.01 to 0.05 (symmetrized)"
        return "same area, different basis vectors"
    if abs(det - 2) < 0.06:
        ra = la / sa
        return "label doubled, label a = %s slab a" % ("sqrt2" if abs(ra - 1.414) < 0.03 else "2" if abs(ra - 2) < 0.03 else "1" if abs(ra - 1) < 0.03 else "other")
    if abs(det - 0.5) < 0.02:
        ra = la / sa
        return "slab doubled, label a = %s slab a" % ("1/sqrt2" if abs(ra - 0.707) < 0.02 else "1" if abs(ra - 1) < 0.02 else "other")
    return "other det %.2f" % det
c = collections.Counter(rel(r) for r in ok)
for k, v in c.most_common(): print(f"  {v:5d} ({100*v/n:5.1f}%)  {k}")
for t in ["hexagonal", "square", "rectangular", "oblique"]:
    rr = [r for r in ok if r["lattice_type"] == t]
    print(t, len(rr), collections.Counter(rel(r) for r in rr).most_common())
    print("   mean |slab a - label a|:", round(float(np.mean([abs(r["surf_abc"][0] - r["label_abc"][0]) for r in rr])), 4), "; fraction with slab a within 0.01 of label a:", round(float(np.mean([abs(r["surf_abc"][0] - r["label_abc"][0]) <= 0.0101 for r in rr])), 3))
rect = [r for r in ok if r["lattice_type"] == "rectangular"]
print("rectangular: label a > label b:", sum(r["label_abc"][0] > r["label_abc"][1] for r in rect), "of", len(rect))
print("label angle triples:", collections.Counter(tuple(r["label_angles"]) for r in ok).most_common(12))
more = [r for r in ok if r["label_natoms"] > r["surf_natoms"]]
print("label cell has more atoms:", len(more), collections.Counter(rel(r) for r in more).most_common())
json.dump({r["index"]: rel(r) for r in ok}, open(f"{out}/cell_relation.json", "w"))
