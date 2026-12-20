"""Check that fast_chain reproduces the jarvis code path, on unmodified and on strained slabs."""
import sys, json, time
import numpy as np
sys.path.insert(0, sys.argv[1])
import stem_chain as sc
import fast_chain as fc
from jarvis.core.atoms import Atoms
out = sys.argv[2]
meta = json.load(open(f"{out}/train_meta.json")); atoms_d = json.load(open(f"{out}/train_c2db_atoms.json"))
rng = np.random.default_rng(7)
idx = rng.choice(len(meta), 25, replace=False)
tj = tf = 0; worst = 0; worst_u8 = 0
for i in idx:
    m = meta[i]; atoms = Atoms.from_dict(atoms_d[m["c2db_id"]])
    cvn, surf = sc.make_surf(atoms)
    for s in [1.0, 1.0031, 0.989]:
        lat = np.array(surf.lattice_mat, float).copy(); cart = np.array(surf.cart_coords, float).copy()
        lat[:, :2] *= s; cart[:, :2] *= s
        surf_s = Atoms(lattice_mat=lat, coords=cart, elements=surf.elements, cartesian=True)
        t = time.time(); ref = sc.simulate_from_surf_jarvis(surf_s); tj += time.time() - t
        t = time.time(); xy, z = fc.cropped_positions(lat, cart, surf.atomic_numbers); raw = fc.render_raw(xy, z); tf += time.time() - t
        scale = np.abs(ref).max()
        d = np.abs(raw - ref).max() / scale if scale > 0 else np.abs(raw - ref).max()
        with np.errstate(all="ignore"):
            u8 = int(np.abs(sc.finish(ref).astype(int) - fc.finish(raw).astype(int)).max())
        worst = max(worst, d); worst_u8 = max(worst_u8, u8)
        if d > 1e-9 or u8 > 0:
            print("DIFF", m["id"], s, d, u8)
print("records", len(idx), "renders", 3 * len(idx), "max relative raw difference", worst, "max uint8 difference", worst_u8)
print("mean seconds per render: jarvis %.3f fast %.4f" % (tj / (3 * len(idx)), tf / (3 * len(idx))))
