"""Stage 2 (random sample of training records): Part A shift check, Part B identification of lattice parameter a, and the control.

Usage: python stage2_sample.py SCRIPTS_DIR OUT_DIR N_SAMPLE SEED WORKER N_WORKERS
"""
import sys, json, time
import numpy as np
sys.path.insert(0, sys.argv[1])
import stem_chain as sc
import fast_chain as fc
from common import parse_answer, lattice_type, match_inplane
from jarvis.core.atoms import Atoms
from jarvis.core.lattice import Lattice

out = sys.argv[2]; n_sample = int(sys.argv[3]); seed = int(sys.argv[4]); worker = int(sys.argv[5]); n_workers = int(sys.argv[6])
meta = json.load(open(f"{out}/train_meta.json")); atoms_d = json.load(open(f"{out}/train_c2db_atoms.json"))
images = np.load(f"{out}/train_images.npy", mmap_mode="r")
sample = sorted(np.random.default_rng(seed).choice(len(meta), n_sample, replace=False).tolist())
mine = sample[worker::n_workers]
KS = list(range(-5, 6))


def blur_wide(wide, raw):
    return fc.gaussian_filter(255 * (wide - raw.min()) / (raw.max() - raw.min()), 1)


def score(xy, z, targets, matchers):
    """Scores of one candidate against each target image."""
    raw = fc.render_raw(xy, z)
    if len(xy) == 0 or raw.max() == raw.min():
        return None
    img = fc.finish(raw).astype(np.float64)
    exp = fc.expected_noisy(fc.normalize_uint8(raw))
    wide = blur_wide(fc.render_wide_raw(xy, z), raw)
    res = {}
    for name in targets:
        t = targets[name].astype(np.float64)
        best, di, dj, int0 = matchers[name].match(wide)
        res[name] = {"ncc0": fc.ncc(img, t), "ncc0_expected": fc.ncc(exp, t), "msd": float(((img - t) ** 2).mean()),
                     "ncc_shift": best, "ncc_shift_subpixel": matchers[name].last_refined, "di": di, "dj": dj, "ncc_interior0": int0}
    return res


rows = []; t0 = time.time()
for n, i in enumerate(mine):
    m = meta[i]; r = {"index": i, "id": m["id"]}
    try:
        abc_l, ang_l, el_l, frac_l = parse_answer(m["answer"])
        atoms = Atoms.from_dict(atoms_d[m["c2db_id"]])
        a_orig = float(np.linalg.norm(np.array(atoms.lattice_mat, float)[0])); a_label = abc_l[0]
        assert abs(a_orig - a_label) < 0.00502, (a_orig, a_label)
        lat_o = np.array(atoms.lattice_mat, float); cart_o = np.array(atoms.cart_coords, float); num_o = np.array(atoms.atomic_numbers)
        cvn, surf = sc.make_surf(atoms)
        lat_s = np.array(surf.lattice_mat, float); cart_s = np.array(surf.cart_coords, float); num_s = np.array(surf.atomic_numbers)
        r.update(a_label=a_label, a_orig=a_orig, surf_abc=list(surf.lattice.abc), label_natoms=len(el_l), surf_natoms=surf.num_atoms,
                 lattice_type=lattice_type(atoms.lattice.abc[0], atoms.lattice.abc[1], atoms.lattice.angles[2]))
        d = np.array(images[i])
        xy0, z0 = fc.cropped_positions(lat_s, cart_s, num_s)
        raw0 = fc.render_raw(xy0, z0)
        r["render_constant"] = bool(len(xy0) == 0 or raw0.max() == raw0.min())
        r["data_max"] = int(d.max())
        if r["render_constant"]:
            rows.append(r); continue
        control = fc.finish(raw0, noise_var=0.02, rng=np.random.default_rng([seed, i]))
        targets = {"data": d, "control": control}
        matchers = {k: fc.TemplateMatcher(v) for k, v in targets.items()}
        r["exact"] = score(xy0, z0, targets, matchers)
        r["ncc_data_vs_control"] = fc.ncc(d, control)
        # residual noise level: dataset image and control image minus the expected noisy image
        exp0 = fc.expected_noisy(fc.normalize_uint8(raw0))
        r["resid_rms_data"] = float(np.sqrt(((d - exp0) ** 2).mean())); r["resid_rms_control"] = float(np.sqrt(((control - exp0) ** 2).mean()))
        r["resid_mean_data"] = float((d - exp0).mean()); r["resid_mean_control"] = float((control - exp0).mean())

        # render from the answer text itself (2-decimal lengths, int() angles, 3-decimal fractional coordinates), full chain
        try:
            lat_t = Lattice.from_parameters(*abc_l, *ang_l).matrix
            atoms_t = Atoms(lattice_mat=lat_t, coords=frac_l, elements=el_l, cartesian=False)
            cvn_t, surf_t = sc.make_surf(atoms_t)
            xyt, zt = fc.cropped_positions(np.array(surf_t.lattice_mat, float), np.array(surf_t.cart_coords, float), np.array(surf_t.atomic_numbers))
            st = score(xyt, zt, {"data": d}, matchers)
            r["from_text"] = {"surf_abc": list(surf_t.lattice.abc), "surf_natoms": surf_t.num_atoms, "score": st["data"] if st else None}
        except Exception as e:
            r["from_text"] = {"error": repr(e)}

        R = match_inplane(lat_o, cart_o, num_o, lat_s, cart_s, num_s) if (np.abs(lat_o[:2, 2]).max() < 1e-3 and np.abs(lat_o[2, :2]).max() < 1e-3) else None
        r["matched"] = R is not None
        if R is not None:
            u = R @ (lat_o[0, :2] / np.linalg.norm(lat_o[0, :2]))  # direction of the label lattice vector a in the slab frame
            r["u"] = u.tolist()
            partb = {"isotropic": [], "uniaxial": []}
            for variant in partb:
                for k in KS:
                    s = (a_label + 0.01 * k) / a_orig
                    F = s * np.eye(2) if variant == "isotropic" else np.eye(2) + (s - 1) * np.outer(u, u)
                    lat = lat_s.copy(); cart = cart_s.copy()
                    lat[:, :2] = lat_s[:, :2] @ F; cart[:, :2] = cart_s[:, :2] @ F
                    xy, z = fc.cropped_positions(lat, cart, num_s)
                    partb[variant].append(score(xy, z, targets, matchers))
            r["partb"] = partb
    except Exception as e:
        import traceback
        r["error"] = repr(e) + traceback.format_exc()[-400:]
    rows.append(r)
    if (n + 1) % 10 == 0:
        print(worker, n + 1, "of", len(mine), round(time.time() - t0), "s", flush=True)
json.dump(rows, open(f"{out}/stage2_worker{worker}.json", "w"))
print("done", len(rows), "errors", sum("error" in r for r in rows), round(time.time() - t0), "s")
