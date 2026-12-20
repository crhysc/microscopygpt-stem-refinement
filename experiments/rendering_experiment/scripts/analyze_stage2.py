"""Summaries for the sample: Part A (shift check), Part B (identification of a), and the control."""
import sys, json, glob, collections
import numpy as np
out = sys.argv[1]
rows = []
for f in sorted(glob.glob(f"{out}/stage2_worker*.json")): rows += json.load(open(f))
rel = json.load(open(f"{out}/cell_relation.json"))
print("sample records", len(rows), "errors", sum("error" in r for r in rows))
for r in rows:
    if "error" in r: print("  ERROR", r["id"], r["error"][:300])
ok = [r for r in rows if "error" not in r]
const = [r for r in ok if r["render_constant"]]
print("constant renders (blank) in sample:", len(const), [(r["id"], r["data_max"]) for r in const])
nc = [r for r in ok if not r["render_constant"] and r.get("exact")]
P = [0, 5, 25, 50, 75, 95, 100]
print("\n=== Part A on the sample (unmodified full-precision structure) ===")
for tg in ("data", "control"):
    v = np.array([r["exact"][tg]["ncc0"] for r in nc]); e = np.array([r["exact"][tg]["ncc0_expected"] for r in nc])
    print(f"{tg:8s} n {len(v)} zero-shift ncc percentiles {P}: {np.round(np.percentile(v, P), 4)} mean {v.mean():.4f}; with expected-noise template mean {e.mean():.4f} median {np.median(e):.4f}")
dd = np.array([r["exact"]["data"]["ncc0"] - r["exact"]["control"]["ncc0"] for r in nc])
print("per-record ncc0(data) - ncc0(control): mean %.5f sd %.5f min %.4f max %.4f" % (dd.mean(), dd.std(), dd.min(), dd.max()))
print("residual rms (image minus expected noisy image), gray levels: data mean %.3f, control mean %.3f; residual mean: data %.3f control %.3f" % (
    np.mean([r["resid_rms_data"] for r in nc]), np.mean([r["resid_rms_control"] for r in nc]), np.mean([r["resid_mean_data"] for r in nc]), np.mean([r["resid_mean_control"] for r in nc])))
print("ncc(dataset image, control image): median %.4f" % np.median([r["ncc_data_vs_control"] for r in nc]))
gap = np.array([r["exact"]["data"]["ncc_shift"] - r["exact"]["data"]["ncc_interior0"] for r in nc])
zero = np.array([r["exact"]["data"]["di"] == 0 and r["exact"]["data"]["dj"] == 0 for r in nc])
print("shift search on the exact structure: best integer shift is (0,0) in %d of %d records; in the others the best shift has ncc higher than zero shift by at most %.5f (a lattice translation gives an equivalent image); max gap overall %.5f" % (zero.sum(), len(nc), gap[~zero].max() if (~zero).any() else 0, gap.max()))

print("\n=== Render from the answer text itself (rounded label structure through the full chain) ===")
ft = [r["from_text"] for r in nc]
err = [f for f in ft if "error" in f or f.get("score") is None]
print("failed or blank:", len(err), [f.get("error", "blank")[:80] for f in err][:5])
sc = [(r, r["from_text"]["score"]) for r in nc if r["from_text"].get("score")]
z = np.array([s["ncc0"] for _, s in sc]); sh = np.array([s["ncc_shift"] for _, s in sc])
print("n", len(sc), "zero-shift ncc > 0.9:", int((z > 0.9).sum()), f"({100*(z > 0.9).mean():.1f}%)", "; shift-optimized ncc > 0.9:", int((sh > 0.9).sum()), f"({100*(sh > 0.9).mean():.1f}%)", "; shift-optimized ncc > 0.95:", int((sh > 0.95).sum()))
print("  shift-optimized ncc percentiles", P, np.round(np.percentile(sh, P), 4))
bad = [(r["id"], round(s["ncc_shift"], 3), rel[str(r["index"])], r["from_text"]["surf_natoms"], r["surf_natoms"]) for r, s in sc if s["ncc_shift"] <= 0.95]
print("  records with shift-optimized ncc <= 0.95:", len(bad), bad[:12])
natdiff = sum(r["from_text"]["surf_natoms"] != r["surf_natoms"] for r, s in sc)
print("  slab from text has a different atom count than slab from the full-precision structure:", natdiff)

print("\n=== Part B ===")
pb = [r for r in nc if "partb" in r and all(c is not None for v in r["partb"].values() for c in v)]
print("records in Part B:", len(pb), "; excluded: blank", len(const), ", no in-plane match (edge-on view)", sum(1 for r in nc if not r.get("matched")), ", other", len(nc) - len(pb) - sum(1 for r in nc if not r.get("matched")))
print("lattice types in Part B:", collections.Counter(r["lattice_type"] for r in pb))
KS = np.arange(-5, 6)
METRICS = [("ncc0", "zero-shift NCC, plain noise-free render", 1), ("ncc0_expected", "zero-shift NCC, expected-noise template", 1), ("msd", "zero-shift mean squared difference", -1),
           ("ncc_shift", "NCC maximized over integer shifts", 1), ("ncc_shift_subpixel", "NCC maximized over shifts, sub-pixel peak", 1)]
def curve(r, variant, tg, metric): return np.array([c[tg][metric] for c in r["partb"][variant]])
def stats(ks):
    ks = np.abs(np.asarray(ks, float)); return "best k=0: %5.1f%%  |k|<=1: %5.1f%%  MAE %.4f A" % (100 * (ks == 0).mean(), 100 * (ks <= 1).mean(), 0.01 * ks.mean())
def quad_k(y):
    c2, c1, c0 = np.polyfit(KS, y, 2)
    if c2 >= 0: return float(KS[np.argmax(y)])
    return float(np.clip(-c1 / (2 * c2), -5, 5))
summary = {}
for variant in ("isotropic", "uniaxial"):
    for tg in ("data", "control"):
        print(f"\n-- variant: {variant}; target image: {'dataset image' if tg == 'data' else 'synthetic control image'} --")
        for metric, desc, sign in METRICS:
            best = [int(KS[np.argmax(sign * curve(r, variant, tg, metric))]) for r in pb]
            print(f"  {desc:45s} all (n={len(pb)}): {stats(best)}")
            summary[(variant, tg, metric)] = best
            if metric in ("ncc0", "ncc_shift_subpixel"):
                for t in ("hexagonal", "square", "rectangular", "oblique"):
                    sel = [b for b, r in zip(best, pb) if r["lattice_type"] == t]
                    if sel: print(f"      {t:12s} (n={len(sel):3d}): {stats(sel)}")
        # quadratic fit of the sub-pixel shift-optimized curve over the 11 candidates
        kq = np.array([quad_k(curve(r, variant, tg, "ncc_shift_subpixel")) for r in pb])
        ktrue = np.array([(r["a_orig"] - r["a_label"]) / 0.01 for r in pb])
        print(f"  {'quadratic fit to sub-pixel shift NCC, then round':45s} all (n={len(pb)}): {stats(np.round(kq))}  ; unrounded: mean |a_fit - a_label| {0.01*np.abs(kq).mean():.4f} A, mean |a_fit - a_full_precision| {0.01*np.abs(kq - ktrue).mean():.4f} A, median {0.01*np.median(np.abs(kq - ktrue)):.4f} A")
        for t in ("hexagonal", "square", "rectangular", "oblique"):
            sel = np.array([r["lattice_type"] == t for r in pb])
            if sel.any(): print(f"      {t:12s} (n={sel.sum():3d}): {stats(np.round(kq[sel]))} ; mean |a_fit - a_full_precision| {0.01*np.abs(kq - ktrue)[sel].mean():.4f} A")
        summary[(variant, tg, "quad")] = np.round(kq).astype(int).tolist()

print("\n=== registration of the k=0 candidate (label-rounded a) and of neighbours ===")
for variant in ("isotropic", "uniaxial"):
    z0 = np.array([curve(r, variant, "data", "ncc0") for r in pb]); zs = np.array([curve(r, variant, "data", "ncc_shift") for r in pb])
    lost = (z0 < zs - 0.05)
    print(f"{variant}: fraction of candidates whose zero-shift NCC is more than 0.05 below the shift-optimized NCC, by k from -5 to 5:", np.round(lost.mean(axis=0), 3).tolist())
    print(f"   shift-optimized NCC averaged over records, by k: {np.round(zs.mean(axis=0), 4).tolist()}")
    zc = np.array([curve(r, variant, "control", "ncc_shift_subpixel") for r in pb]); zd = np.array([curve(r, variant, "data", "ncc_shift_subpixel") for r in pb])
    print(f"   sub-pixel shift NCC minus its k=0 value, mean over records, dataset: {np.round((zd - zd[:, 5:6]).mean(axis=0), 5).tolist()}")
    print(f"   sub-pixel shift NCC minus its k=0 value, mean over records, control: {np.round((zc - zc[:, 5:6]).mean(axis=0), 5).tolist()}")
agree = np.mean(np.array(summary[("isotropic", "data", "ncc_shift_subpixel")]) == np.array(summary[("isotropic", "control", "ncc_shift_subpixel")]))
print("isotropic: best k identical for dataset image and control image in %.1f%% of records" % (100 * agree))
json.dump({"|".join(k): v for k, v in summary.items()}, open(f"{out}/partb_best_k.json", "w"))
