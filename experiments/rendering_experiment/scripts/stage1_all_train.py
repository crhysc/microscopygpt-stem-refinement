"""Stage 1 (all training records): cell-choice statistics (Part C) and zero-shift fidelity of the noise-free render (Part A base).

Usage: python stage1_all_train.py SCRIPTS_DIR OUT_DIR
Reads only OUT_DIR/train_meta.json, train_c2db_atoms.json and train_images.npy, which contain training records only.
"""
import sys, json, time, pickle
import numpy as np
sys.path.insert(0, sys.argv[1])
import stem_chain as sc
import fast_chain as fc
from common import parse_answer, lattice_type, match_inplane
from jarvis.core.atoms import Atoms

out = sys.argv[2]
meta = json.load(open(f"{out}/train_meta.json")); atoms_d = json.load(open(f"{out}/train_c2db_atoms.json"))
images = np.load(f"{out}/train_images.npy", mmap_mode="r")
DIH = {"identity": lambda x: x, "transpose": lambda x: x.T, "flip_rows": lambda x: x[::-1], "flip_cols": lambda x: x[:, ::-1],
       "rot180": lambda x: x[::-1, ::-1], "transpose_flip_rows": lambda x: x.T[::-1], "transpose_flip_cols": lambda x: x.T[:, ::-1],
       "anti_transpose": lambda x: x.T[::-1, ::-1]}
rows = []; slabs = {}
t0 = time.time()
for m in meta:
    i = m["index"]; r = {"index": i, "id": m["id"]}
    try:
        abc_l, ang_l, el_l, frac_l = parse_answer(m["answer"])
        atoms = Atoms.from_dict(atoms_d[m["c2db_id"]])
        lat_o = np.array(atoms.lattice_mat, float); cart_o = np.array(atoms.cart_coords, float); num_o = np.array(atoms.atomic_numbers)
        r.update(label_abc=abc_l, label_angles=ang_l, label_natoms=len(el_l), orig_abc=list(atoms.lattice.abc), orig_angles=list(atoms.lattice.angles),
                 orig_natoms=atoms.num_atoms, orig_c_along_z=bool(np.abs(lat_o[:2, 2]).max() < 1e-3 and np.abs(lat_o[2, :2]).max() < 1e-3),
                 lattice_type=lattice_type(atoms.lattice.abc[0], atoms.lattice.abc[1], atoms.lattice.angles[2]))
        cvn, surf = sc.make_surf(atoms)
        lat_s = np.array(surf.lattice_mat, float); cart_s = np.array(surf.cart_coords, float); num_s = np.array(surf.atomic_numbers)
        r.update(cvn_abc=list(cvn.lattice.abc), cvn_angles=list(cvn.lattice.angles), cvn_natoms=cvn.num_atoms,
                 surf_abc=list(surf.lattice.abc), surf_angles=list(surf.lattice.angles), surf_natoms=surf.num_atoms)
        R = match_inplane(lat_o, cart_o, num_o, lat_s, cart_s, num_s) if r["orig_c_along_z"] else None
        r["matched"] = R is not None
        if R is not None:
            AB = lat_o[:2, :2] @ R.T  # label a and b vectors in the slab frame (rows)
            M = AB @ np.linalg.inv(lat_s[:2, :2])  # label basis expressed in the slab in-plane basis
            r.update(R=R.tolist(), M=np.round(M, 4).tolist(), detM=float(np.linalg.det(M)))
        slabs[i] = (lat_s, cart_s, num_s)
        xy, z = fc.cropped_positions(lat_s, cart_s, num_s)
        raw = fc.render_raw(xy, z)
        img = fc.finish(raw); d = np.array(images[i])
        r.update(n_cropped=int(len(xy)), render_constant=bool(raw.max() == raw.min()), data_min=int(d.min()), data_max=int(d.max()), data_mean=float(d.mean()),
                 data_std=float(d.std()), ncc0=fc.ncc(img, d), ncc0_expected=fc.ncc(fc.expected_noisy(fc.normalize_uint8(raw)), d))
        if not r["render_constant"]:
            r["ncc_dihedral"] = {k: fc.ncc(f(img), d) for k, f in DIH.items()}
            if not (r["ncc0"] > 0.9):
                w = fc.render_wide_raw(xy, z)
                w = fc.gaussian_filter(255 * (w - raw.min()) / (raw.max() - raw.min()), 1)
                best = {}
                for k, f in DIH.items():
                    best[k] = fc.TemplateMatcher(f(d) if k == "identity" else DIH[k](d)).match(w)[:3]
                r["shift_search_dihedral"] = best
    except Exception as e:
        r["error"] = repr(e)
    rows.append(r)
    if (i + 1) % 500 == 0:
        print(i + 1, "records", round(time.time() - t0), "s", flush=True)
json.dump(rows, open(f"{out}/stage1.json", "w"))
pickle.dump(slabs, open(f"{out}/slabs.pkl", "wb"))
print("done", len(rows), "errors", sum("error" in r for r in rows), round(time.time() - t0), "s")
