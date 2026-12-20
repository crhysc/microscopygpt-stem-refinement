"""Summaries for Part A (zero-shift fidelity, all training records) and Part C (cell choice)."""
import sys, json, collections
import numpy as np
out = sys.argv[1]
rows = json.load(open(f"{out}/stage1.json"))
print("records", len(rows), "errors", sum("error" in r for r in rows))
for r in rows:
    if "error" in r: print("  ERROR", r["id"], r["error"][:200])
ok = [r for r in rows if "error" not in r]
print("orig cell has c along z and a, b in plane:", sum(r["orig_c_along_z"] for r in ok))
print("label natoms == original natoms:", sum(r["label_natoms"] == r["orig_natoms"] for r in ok))

print("\n=== Part A base, all training records ===")
const = [r for r in ok if r["render_constant"]]
print("render is constant (no atom in view):", len(const))
print("  dataset image max for these: ", np.percentile([r["data_max"] for r in const], [0, 50, 100]) if const else None, " dataset image std:", np.percentile([r["data_std"] for r in const], [0, 50, 100]) if const else None)
nc = [r for r in ok if not r["render_constant"]]
v = np.array([r["ncc0"] for r in nc])
print("non-constant renders:", len(nc), "ncc0 percentiles 0,1,5,25,50,75,95,100:", np.round(np.percentile(v, [0, 1, 5, 25, 50, 75, 95, 100]), 4), "mean", v.mean().round(4))
ve = np.array([r["ncc0_expected"] for r in nc]); print("ncc with expected-noise template: median", np.median(ve).round(4), "mean", ve.mean().round(4))
for lo, hi in [(-1, 0.5), (0.5, 0.9), (0.9, 0.95), (0.95, 0.97), (0.97, 0.98), (0.98, 0.99), (0.99, 1.01)]:
    print(f"  ncc0 in [{lo},{hi}): {int(((v >= lo) & (v < hi)).sum())}")
print("data_max distribution of dataset images overall percentiles 0,1,5,50:", np.percentile([r["data_max"] for r in ok], [0, 1, 5, 50]))
low = [r for r in nc if not r["ncc0"] > 0.9]
print("records with ncc0 <= 0.9:", len(low))
cat = collections.Counter()
for r in low:
    dih = r["ncc_dihedral"]; bestd = max(dih, key=dih.get)
    ss = r.get("shift_search_dihedral", {}); bests = max(ss, key=lambda k: ss[k][0]) if ss else None
    print("  ", r["id"], "matched", r["matched"], "ncc0 %.3f" % r["ncc0"], "best dihedral", bestd, "%.3f" % dih[bestd], "| shift search best", bests, ss.get(bests), "identity", ss.get("identity"),
          "| surf_abc", np.round(r["surf_abc"], 2), "label", r["label_abc"], "natoms label/surf", r["label_natoms"], r["surf_natoms"], "data_max", r["data_max"])
# the transposed image: how often is transpose at least as good
tr = np.array([r["ncc_dihedral"]["transpose"] for r in nc]); print("mean ncc of transposed render:", tr.mean().round(3), "; records where another dihedral orientation beats identity by more than 0.01:",
      sum(max(r["ncc_dihedral"].values()) > r["ncc_dihedral"]["identity"] + 0.01 for r in nc))
print("unmatched (view not along layer normal) records:", sum(not r["matched"] for r in ok), "of which constant render:", sum((not r["matched"]) and r["render_constant"] for r in ok))
print("constant renders that are matched:", [(r["id"], r["surf_abc"]) for r in const if r["matched"]])

print("\n=== Part C, cell choice, all training records ===")
n = len(ok)
def rel(r):
    """Kind of relation between the label cell (original C2DB cell) and the slab cell used for rendering."""
    if not r["matched"]:
        return "slab view is not along the layer normal (no in-plane match)"
    M = np.array(r["M"]); det = abs(r["detM"]); A = np.abs(M)
    isint = np.allclose(M, np.round(M), atol=1e-3)
    if abs(det - 1) < 1e-3 and isint:
        la, lb = r["label_abc"][:2]; sa, sb = r["surf_abc"][:2]
        if abs(sa - la) <= 0.0101 and abs(sb - lb) <= 0.0101:
            if np.allclose(A, np.eye(2), atol=1e-3): return "same cell, same a and b vectors (up to sign)"
            if abs(la - lb) <= 0.0101:
                return "same size cell, a equals b, different but equivalent-length basis vectors"
            return "same size cell, same lengths, different basis vectors"
        if abs(sa - lb) <= 0.0101 and abs(sb - la) <= 0.0101: return "same size cell with a and b swapped"
        return "same area cell, different basis (different a or b length)"
    if det > 1 + 1e-3:
        return f"label cell is {det:.3g} times the slab cell"
    return f"slab cell is {1/det:.3g} times the label cell"
c = collections.Counter(rel(r) for r in ok)
for k, v in c.most_common(): print(f"  {v:5d} ({100*v/n:5.1f}%)  {k}")
agree_a = [abs(r["surf_abc"][0] - r["label_abc"][0]) <= 0.0101 for r in ok]
agree_a_round = [abs(round(r["surf_abc"][0], 2) - r["label_abc"][0]) < 1e-6 for r in ok]
agree_ab = [abs(r["surf_abc"][0] - r["label_abc"][0]) <= 0.0101 and abs(r["surf_abc"][1] - r["label_abc"][1]) <= 0.0101 for r in ok]
print("slab a within 0.01 of label a:", sum(agree_a), f"({100*np.mean(agree_a):.1f}%)", "; slab a rounded to 2 decimals equals label a:", sum(agree_a_round), f"({100*np.mean(agree_a_round):.1f}%)")
print("slab a and b both within 0.01 of label a and b:", sum(agree_ab), f"({100*np.mean(agree_ab):.1f}%)")
print("slab a within 0.01 of label b (but not of label a):", sum((abs(r["surf_abc"][0] - r["label_abc"][1]) <= 0.0101) and not g for r, g in zip(ok, agree_a)))
print("atom count agrees (label vs slab):", sum(r["label_natoms"] == r["surf_natoms"] for r in ok), f"({100*np.mean([r['label_natoms'] == r['surf_natoms'] for r in ok]):.1f}%)",
      "; label has more:", sum(r["label_natoms"] > r["surf_natoms"] for r in ok), "; slab has more:", sum(r["label_natoms"] < r["surf_natoms"] for r in ok))
print("atom-count ratio label/slab:", sorted(collections.Counter(round(r["label_natoms"] / r["surf_natoms"], 3) for r in ok).items()))
print("mean |slab a - label a| over all records (the error of answering with the rendering cell's a):", np.mean([abs(r["surf_abc"][0] - r["label_abc"][0]) for r in ok]).round(4))
print("ratio slab a / label a where they disagree:", collections.Counter(round(r["surf_abc"][0] / r["label_abc"][0], 2) for r, g in zip(ok, agree_a) if not g).most_common(15))
by = collections.defaultdict(list)
for r, g in zip(ok, agree_a): by[r["lattice_type"]].append(g)
print("by lattice type (count, fraction with slab a within 0.01 of label a):", {k: (len(v), round(float(np.mean(v)), 3)) for k, v in by.items()})
print("M matrices (label basis in slab basis), most common:")
for k, v in collections.Counter(json.dumps(np.round(np.array(r["M"]), 2).tolist()) for r in ok if r["matched"]).most_common(14): print("   ", v, k)

more = [r for r in ok if r["label_natoms"] > r["surf_natoms"]]
print("\nlabel cell has more atoms than slab cell:", len(more))
mm = [r for r in more if r["matched"]]
print("  of these matched in plane:", len(mm), "; relation counts:", collections.Counter(rel(r) for r in more).most_common())
vv = np.array([r["ncc0"] for r in more if not r["render_constant"]])
print("  zero-shift ncc of slab-cell render against dataset image for these: n", len(vv), "median", np.median(vv).round(4), "min", vv.min().round(4), "fraction > 0.95:", (vv > 0.95).mean().round(3), "; constant renders:", sum(r["render_constant"] for r in more))
print("  label a / slab a for these:", collections.Counter(round(r["label_abc"][0] / r["surf_abc"][0], 2) for r in mm).most_common(10))
print("  M for these:", collections.Counter(json.dumps(np.round(np.array(r["M"]), 2).tolist()) for r in mm).most_common(8))
less = [r for r in ok if r["label_natoms"] < r["surf_natoms"]]
print("slab cell has more atoms than label cell:", len(less), collections.Counter(rel(r) for r in less).most_common(), "label lattice types", collections.Counter(r["lattice_type"] for r in less))
print("  label a / slab a for these:", collections.Counter(round(r["label_abc"][0] / r["surf_abc"][0], 2) for r in less if r["matched"]).most_common(10))
un = [r for r in ok if not r["matched"]]
print("unmatched:", len(un), "lattice types", collections.Counter(r["lattice_type"] for r in un), "; render constant", sum(r["render_constant"] for r in un))
vv = np.array([r["ncc0"] for r in un if not r["render_constant"]]); print("  ncc0 of non-constant unmatched: n", len(vv), "median", np.median(vv).round(3) if len(vv) else None, "min", vv.min().round(3) if len(vv) else None)
print("  examples:", [(r["id"], r["label_abc"], np.round(r["surf_abc"], 2).tolist()) for r in un[:6]])
print("  is one of the slab in-plane lengths equal to label c (the vacuum axis)?", sum(min(abs(r["surf_abc"][0] - r["label_abc"][2]), abs(r["surf_abc"][1] - r["label_abc"][2])) < 0.02 for r in un))
