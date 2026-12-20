import sys, json, time
import numpy as np
sys.path.insert(0, sys.argv[1])
from stem_chain import *
out = sys.argv[2]
meta = json.load(open(f"{out}/train_meta.json")); atoms_d = json.load(open(f"{out}/train_c2db_atoms.json"))
images = np.load(f"{out}/train_images.npy", mmap_mode="r")
for i in [0, 1, 2, 3, 4, 5]:
    m = meta[i]; atoms = Atoms.from_dict(atoms_d[m["c2db_id"]])
    t = time.time(); cvn, surf = make_surf(atoms); t1 = time.time() - t
    t = time.time(); arr = simulate_from_surf_jarvis(surf); t2 = time.time() - t
    img = finish(arr); d = np.array(images[i])
    print(m["id"], "nat", atoms.num_atoms, cvn.num_atoms, "abc", np.round(atoms.lattice.abc, 3), np.round(surf.lattice.abc, 3),
          "t_surf %.2f t_sim %.2f" % (t1, t2), "ncc %.4f T %.4f" % (ncc(img, d), ncc(img.T, d)), "render min/max", img.min(), img.max(), "data", d.min(), d.max(), flush=True)
    np.save(f"{out}/probe_{i}.npy", np.stack([img, d]))
