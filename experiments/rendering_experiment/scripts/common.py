"""Shared helpers: answer-text parsing, lattice type, and in-plane matching of the original cell to the rendered slab."""
import numpy as np
from scipy.spatial import cKDTree


def parse_answer(answer):
    lines = answer.strip("\n").split("\n")
    abc = [float(x) for x in lines[0].split()]
    ang = [int(x) for x in lines[1].split()]
    elements, frac = [], []
    for ln in lines[2:]:
        ln = ln.split(". The miller index")[0]
        p = ln.split()
        elements.append(p[0]); frac.append([float(x) for x in p[1:4]])
    return abc, ang, elements, frac


def lattice_type(a, b, gamma):
    """Two-dimensional lattice type from the full-precision original cell."""
    same = abs(a - b) < 0.005
    if same and (abs(gamma - 120) < 0.05 or abs(gamma - 60) < 0.05):
        return "hexagonal"
    if abs(gamma - 90) < 0.05:
        return "square" if same else "rectangular"
    return "oblique"


def cloud(lat, cart, numbers, center, rmax):
    """Projected (xy) positions and species of all atoms within rmax of atom `center`, with in-plane periodic images."""
    a1 = lat[0, :2]; a2 = lat[1, :2]
    area = abs(a1[0] * a2[1] - a1[1] * a2[0])
    n1 = int(np.ceil(rmax / (area / np.linalg.norm(a2)))) + 1
    n2 = int(np.ceil(rmax / (area / np.linalg.norm(a1)))) + 1
    ii, jj = np.meshgrid(np.arange(-n1, n1 + 1), np.arange(-n2, n2 + 1), indexing="ij")
    shifts = ii.reshape(-1, 1) * a1[None] + jj.reshape(-1, 1) * a2[None]
    pts = (cart[:, None, :2] + shifts[None]).reshape(-1, 2) - cart[center, :2]
    z = np.repeat(numbers, len(shifts))
    keep = np.hypot(pts[:, 0], pts[:, 1]) <= rmax
    return pts[keep], z[keep]


def _covered(p, zp, q, zq, tol):
    for s in np.unique(zp):
        qs = q[zq == s]
        if len(qs) == 0:
            return False
        d, _ = cKDTree(qs).query(p[zp == s])
        if d.max() > tol:
            return False
    return True


def match_inplane(lat_o, cart_o, num_o, lat_s, cart_s, num_s, rmax=9.0, rtest=7.0, tol=0.08):
    """Find a 2x2 orthogonal matrix R with p_slab = R @ p_original for the projected crystals. Returns None when there is none."""
    lat_o = np.asarray(lat_o, float); cart_o = np.asarray(cart_o, float); num_o = np.asarray(num_o)
    lat_s = np.asarray(lat_s, float); cart_s = np.asarray(cart_s, float); num_s = np.asarray(num_s)
    species, counts = np.unique(num_o, return_counts=True)
    s0 = species[np.argmin(counts)]
    if s0 not in num_s:
        return None
    c0 = int(np.where(num_o == s0)[0][0])
    po, zo = cloud(lat_o, cart_o, num_o, c0, rmax)
    do = np.hypot(po[:, 0], po[:, 1])
    cand = np.where(do > 0.3)[0]
    if len(cand) == 0:
        return None
    iv = cand[np.argmin(do[cand])]
    v = po[iv]; sv = zo[iv]; lv = do[iv]; av = np.arctan2(v[1], v[0])
    in_o = do <= rtest
    seen = []
    for j in np.where(num_s == s0)[0]:
        if any(np.hypot(*(cart_s[j, :2] - q)) < 1e-3 for q in seen):
            continue
        seen.append(cart_s[j, :2].copy())
        ps, zs = cloud(lat_s, cart_s, num_s, int(j), rmax)
        ds = np.hypot(ps[:, 0], ps[:, 1])
        in_s = ds <= rtest - 0.3
        for iw in np.where((zs == sv) & (np.abs(ds - lv) < 0.06))[0]:
            aw = np.arctan2(ps[iw, 1], ps[iw, 0])
            for det in (1, -1):
                if det == 1:
                    t = aw - av
                    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
                else:
                    t = aw + av
                    R = np.array([[np.cos(t), np.sin(t)], [np.sin(t), -np.cos(t)]])
                pr = po @ R.T
                if _covered(pr[in_o], zo[in_o], ps, zs, tol) and _covered(ps[in_s], zs[in_s], pr, zo, tol):
                    return R
    return None
