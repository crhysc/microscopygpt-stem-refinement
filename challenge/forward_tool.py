"""The forward modeling tool: a deterministic comparison of a written structure with the observed STEM image.

`run_tool(image, text, formula)` returns a dictionary with the plain-text report and the fitted numbers.
It needs only numpy and scipy. The rendering code is fast_chain.py, the numpy version of the public code
that drew the dataset images.

The tool does not run the jarvis conventional-cell conversion on the text. It searches over the placement
of the written crystal in the image (which lattice direction runs along the image rows, mirrored or not,
and the shift), then fits the in-plane lattice with the written fractional coordinates held fixed.
"""
import math
import os
import re

import numpy as np
import scipy.fft as sfft
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.optimize import minimize

import fast_chain as fc

PX = 0.05
VIEW = PX * 255
HALF_VIEW = VIEW / 2 + 0.7
HALF_WIDE = PX * 511 / 2 + 2.6
SYMBOLS = (
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr "
    "Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir "
    "Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr"
).split()
NUMBER = {symbol: k + 1 for k, symbol in enumerate(SYMBOLS)}
DIRECTIONS = [(1, 0), (0, 1), (1, 1), (1, -1), (2, 1), (1, 2), (2, -1), (1, -2)]
DIRECTION_NAMES = {(1, 0): "a", (0, 1): "b", (1, 1): "a+b", (1, -1): "a-b", (2, 1): "2a+b", (1, 2): "a+2b",
                   (2, -1): "2a-b", (1, -2): "a-2b"}
BLANK_STD = 12.0
# STEM_MEASURED_LATTICE=1: the lattice measured from the image alone is part of the first-proposal input and of the
# report (strategy C). The default is the form of the texts that the adapters of the run mixed_v1 were trained on.
MEASURED = os.environ.get("STEM_MEASURED_LATTICE", "0") == "1"
MEASURED_LOW_QUALITY = 0.9
_HANN = {n: np.outer(np.hanning(n), np.hanning(n)) for n in (128, 256)}


# ---------------------------------------------------------------- text

def parse_structure(text):
    """Lengths, angles, elements and fractional coordinates of an answer text, or None when it cannot be read.

    Two departures from the form of the dataset answers are accepted: the six lattice numbers on one line, and an
    answer that was cut off at the limit of new tokens (every whole atom line is kept, the unfinished ending is dropped).
    """
    try:
        text = text.strip()
        complete = ". The miller index" in text
        head = text.split(". The miller index")[0]
        if not complete:
            # the answer was cut off: remove a begun closing sentence such as ". The mill" from the end
            head = re.sub(r"\.[ \t]*(?:T[^\n]*)?$", "", head)
        lines = [line for line in head.split("\n") if line.strip()]
        first = lines[0].split()
        if len(first) == 6:
            # the lengths and the angles were written on one line
            lengths, angles, atom_lines = [float(x) for x in first[:3]], [float(x) for x in first[3:]], lines[1:]
        else:
            lengths, angles, atom_lines = [float(x) for x in first], [float(x) for x in lines[1].split()], lines[2:]
        if not complete and len(atom_lines) > 1:
            # the last atom line of an answer that was cut off is kept only when it is whole (three decimals written)
            last = atom_lines[-1].split()
            if len(last) != 4 or not re.fullmatch(r"-?\d+\.\d{3}", last[3]):
                atom_lines = atom_lines[:-1]
        elements, frac = [], []
        for line in atom_lines:
            parts = line.split()
            if len(parts) != 4 or parts[0] not in NUMBER:
                return None
            elements.append(parts[0])
            frac.append([float(x) for x in parts[1:]])
        values = np.array(lengths + angles + [x for row in frac for x in row])
        if len(lengths) != 3 or len(angles) != 3 or not elements or len(elements) > 80 or not np.isfinite(values).all():
            return None
        if min(lengths) <= 0.5 or max(lengths) > 80 or min(angles) < 20 or max(angles) > 160:
            return None
        return {"lengths": lengths, "angles": angles, "elements": elements, "frac": np.array(frac, float)}
    except Exception:
        return None


def parse_formula(formula):
    counts = {}
    for symbol, number in re.findall(r"([A-Z][a-z]?)(\d*)", formula):
        counts[symbol] = counts.get(symbol, 0) + (int(number) if number else 1)
    return counts


def formula_units(elements, formula):
    """Number of formula units when the element counts are a whole multiple of the formula, else None."""
    want = parse_formula(formula)
    have = {}
    for element in elements:
        have[element] = have.get(element, 0) + 1
    if not want or set(want) != set(have):
        return None
    ratio = have[next(iter(want))] / want[next(iter(want))]
    if all(abs(have[e] - ratio * want[e]) < 1e-9 for e in want):
        return ratio
    return None


def composition_text(elements):
    have = {}
    for element in elements:
        have[element] = have.get(element, 0) + 1
    return " ".join(f"{e}{n}" for e, n in have.items())


# ---------------------------------------------------------------- geometry

def restore_gamma(a, b, gamma):
    """The true in-plane angle behind a written one (the labels cut the angle off with int()), and the kind of fit."""
    same = abs(a - b) <= 0.011
    if float(gamma).is_integer():
        g = int(gamma)
        if same and g in (119, 120):
            return 120.0, "hexagonal"
        if same and g in (59, 60):
            return 60.0, "hexagonal"
        if g in (89, 90):
            return 90.0, "square" if same else "rectangular"
        return g + 0.5, "oblique"
    return float(gamma), "oblique"


def lattice_type(a, b, gamma):
    same = abs(a - b) < 0.015
    if same and (abs(gamma - 120) < 0.25 or abs(gamma - 60) < 0.25):
        return "hexagonal"
    if abs(gamma - 90) < 0.25:
        return "square" if same else "rectangular"
    return "oblique"


def cell_vectors(a, b, gamma):
    g = math.radians(gamma)
    return np.array([[a, 0.0], [b * math.cos(g), b * math.sin(g)]])


def cell_of(u, v):
    """Lengths and angle of the cell spanned by two in-plane vectors."""
    lu, lv = float(np.hypot(*u)), float(np.hypot(*v))
    return lu, lv, math.degrees(math.acos(max(-1.0, min(1.0, float(u @ v) / (lu * lv)))))


def placement_matrix(cell, direction, mirror, sign):
    """Orthogonal matrix that turns the lattice direction m*a + n*b onto the image row axis."""
    d = sign * (direction[0] * cell[0] + direction[1] * cell[1])
    t = math.atan2(d[1], d[0])
    rotation = np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]])
    if mirror:
        rotation = np.array([[1.0, 0.0], [0.0, -1.0]]) @ rotation
    return rotation


class Crystal:
    def __init__(self, parsed):
        self.a, self.b, self.c = parsed["lengths"]
        self.alpha, self.beta, self.gamma_written = parsed["angles"]
        self.gamma, self.kind = restore_gamma(self.a, self.b, self.gamma_written)
        self.frac = parsed["frac"]
        self.elements = parsed["elements"]
        self.numbers = np.array([NUMBER[e] for e in self.elements])

    def atoms_xy(self, a, b, gamma):
        cell = cell_vectors(a, b, gamma)
        g = math.radians(gamma)
        cx = self.c * math.cos(math.radians(self.beta))
        cy = self.c * (math.cos(math.radians(self.alpha)) - math.cos(math.radians(self.beta)) * math.cos(g)) / math.sin(g)
        return cell, self.frac[:, :2] @ cell + self.frac[:, 2:3] * np.array([[cx, cy]])

    def tiled(self, a, b, gamma, placement, shift, half):
        """Projected positions (relative to the view centre) and atomic numbers of all atoms within the half-width."""
        cell, atoms = self.atoms_xy(a, b, gamma)
        rotation = placement_matrix(cell, *placement)
        basis = cell @ rotation.T
        atoms = atoms @ rotation.T + np.asarray(shift, float)
        reach = half + float(np.abs(atoms).max()) + 1e-6
        corners = np.array([[reach, reach], [reach, -reach], [-reach, reach], [-reach, -reach]]) @ np.linalg.inv(basis)
        lo = np.floor(corners.min(axis=0)).astype(int)
        hi = np.ceil(corners.max(axis=0)).astype(int)
        if (hi - lo + 1).prod() * len(atoms) > 400000:
            return np.zeros((0, 2)), np.zeros(0, int)
        ii, jj = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1), indexing="ij")
        points = ii.reshape(-1, 1) * basis[0][None] + jj.reshape(-1, 1) * basis[1][None]
        xy = (atoms[:, None, :] + points[None]).reshape(-1, 2)
        z = np.repeat(self.numbers, len(points))
        keep = (np.abs(xy[:, 0]) <= half) & (np.abs(xy[:, 1]) <= half)
        return xy[keep], z[keep]


# ---------------------------------------------------------------- image comparison

def fourier_block(image, reach=28):
    """Magnitudes of the Fourier transform of an image (128 or 256 pixels covering 12.8 angstrom) near the centre, without the centre itself."""
    n = image.shape[0]
    x = np.asarray(image, np.float64)
    magnitude = np.abs(sfft.fftshift(sfft.fft2((x - x.mean()) * _HANN[n])))
    c = n // 2
    block = magnitude[c - reach:c + reach + 1, c - reach:c + reach + 1]
    return block[_BLOCK_MASK]


_yy, _xx = np.mgrid[-28:29, -28:29]
_BLOCK_MASK = (_yy ** 2 + _xx ** 2) > 2.5 ** 2


def correlation(u, v):
    u = u - u.mean()
    v = v - v.mean()
    d = math.sqrt(float((u * u).sum() * (v * v).sum()))
    return float((u * v).sum() / d) if d > 0 else -1.0


def repeat_distances(image, count=6):
    """The strongest repeat distances in the Fourier transform of the image: (distance in angstrom, direction in degrees, relative strength)."""
    x = np.asarray(image, np.float64)
    magnitude = np.abs(sfft.fftshift(sfft.fft2((x - x.mean()) * _HANN[256], s=(1024, 1024))))
    c = 512
    reach = 150
    block = magnitude[c - reach:c + reach + 1, c - reach:c + reach + 1]
    rows, cols = np.mgrid[-reach:reach + 1, -reach:reach + 1]
    radius = np.hypot(rows, cols)
    peaks = (block == maximum_filter(block, size=13)) & (radius >= 4.5) & (radius <= reach - 1)
    peaks &= (cols > 0) | ((cols == 0) & (rows > 0))
    found = sorted(((block[r, k], rows[r, k], cols[r, k]) for r, k in zip(*np.nonzero(peaks))), reverse=True)
    if not found:
        return []
    top = found[0][0]
    out = []
    for strength, row, col in found[:count]:
        if strength < 0.12 * top:
            break
        # the position of the peak between the grid points, from a parabola through the logarithms of three magnitudes per axis
        r, k = row + reach, col + reach
        logs = np.log(block[r - 1:r + 2, k - 1:k + 2] + 1e-12)
        for axis, (lo, mid, hi) in enumerate(((logs[0, 1], logs[1, 1], logs[2, 1]), (logs[1, 0], logs[1, 1], logs[1, 2]))):
            curvature = lo - 2 * mid + hi
            offset = 0.5 * (lo - hi) / curvature if curvature < 0 else 0.0
            if axis == 0:
                row = row + max(-0.5, min(0.5, offset))
            else:
                col = col + max(-0.5, min(0.5, offset))
        # the direction is measured in the picture: counterclockwise from the horizontal, between 0 and 180 degrees
        angle = round(math.degrees(math.atan2(-row, col))) % 180
        out.append((51.2 / math.hypot(row, col), angle, 100.0 * strength / top))
    return out


class Comparison:
    """One observed image and one written crystal."""

    def __init__(self, image, crystal):
        self.crystal = crystal
        self.observed = np.asarray(image, np.float64)
        self.matcher = fc.TemplateMatcher(self.observed)
        self.block_full = fourier_block(self.observed)
        half = self.observed.reshape(128, 2, 128, 2).mean(axis=(1, 3))
        self.block_half = fourier_block(half)
        # the interior of the half-resolution image, prepared for sliding over a 256 pixel half-resolution image
        t = half[20:108, 20:108]
        self.half_n = t.shape[0]
        self.half_t0 = t - t.mean()
        self.half_norm = math.sqrt(float((self.half_t0 ** 2).sum()))
        pad = np.zeros((256, 256))
        pad[:self.half_n, :self.half_n] = self.half_t0
        self.half_ft = np.conj(sfft.rfft2(pad))
        self.calls = 0

    def half_real(self, a, b, gamma, placement):
        """Highest real-space correlation over shifts, at half resolution (a fast version of best_shift without the shift)."""
        self.calls += 1
        xy, z = self.crystal.tiled(a, b, gamma, placement, (0.0, 0.0), 0.1 * 255 / 2 + 2.6)
        if len(xy) == 0:
            return -1.0
        w = fc.render_raw(xy, z, n_px=256, px_scale=0.1, margin=24, eps=2.5)
        n = self.half_n
        valid = 256 - n + 1
        numerator = sfft.irfft2(sfft.rfft2(w) * self.half_ft, s=w.shape)[:valid, :valid]
        c1 = np.pad(np.cumsum(np.cumsum(w, 0), 1), ((1, 0), (1, 0)))
        c2 = np.pad(np.cumsum(np.cumsum(w * w, 0), 1), ((1, 0), (1, 0)))
        s1 = c1[n:, n:] - c1[:-n, n:] - c1[n:, :-n] + c1[:-n, :-n]
        s2 = c2[n:, n:] - c2[:-n, n:] - c2[n:, :-n] + c2[:-n, :-n]
        denominator = np.sqrt(np.maximum(s2 - s1 * s1 / (n * n), 0)) * self.half_norm
        with np.errstate(invalid="ignore", divide="ignore"):
            cc = np.where(denominator > 1e-9, numerator / denominator, -1.0)
        return float(cc.max())

    def coarse(self, a, b, gamma, placement):
        """Fourier-space agreement at half resolution; it does not depend on the shift."""
        self.calls += 1
        xy, z = self.crystal.tiled(a, b, gamma, placement, (0.0, 0.0), PX * 254 / 2 + 0.7)
        if len(xy) == 0:
            return -1.0
        raw = fc.render_raw(xy, z, n_px=128, px_scale=0.1, margin=24)
        if raw.max() == raw.min():
            return -1.0
        return correlation(fourier_block(raw), self.block_half)

    def template(self, a, b, gamma, placement, shift):
        xy, z = self.crystal.tiled(a, b, gamma, placement, shift, HALF_VIEW)
        if len(xy) == 0:
            return None
        raw = fc.render_raw(xy, z, margin=48)
        if raw.max() == raw.min():
            return None
        return fc.expected_noisy(fc.normalize_uint8(raw))

    def real(self, a, b, gamma, placement, shift):
        """Real-space agreement: correlation of the observed image with the simulated image at a given shift."""
        self.calls += 1
        t = self.template(a, b, gamma, placement, shift)
        return -1.0 if t is None else fc.ncc(t, self.observed)

    def best_shift(self, a, b, gamma, placement):
        """Highest correlation over whole-pixel shifts, and the shift (in angstrom) that gives it."""
        self.calls += 1
        xy, z = self.crystal.tiled(a, b, gamma, placement, (0.0, 0.0), HALF_WIDE)
        if len(xy) == 0:
            return -1.0, (0.0, 0.0)
        wide = gaussian_filter(fc.render_wide_raw(xy, z), 1)
        value, di, dj, _ = self.matcher.match(wide)
        return value, (-di * PX, -dj * PX)


def scan(function, values, prefer=None):
    """The value with the highest score. With `prefer`, a slight penalty on the distance from it breaks ties."""
    scores = [function(v) for v in values]
    ranked = scores if prefer is None else [x - 0.02 * abs(v - prefer) for x, v in zip(scores, values)]
    k = int(np.argmax(ranked))
    return values[k], scores[k]


def fit(comparison):
    """Placement search, coarse scan and fine fit. Returns a dictionary of numbers, or None when nothing can be simulated."""
    crystal = comparison.crystal
    a0, b0, g0, kind = crystal.a, crystal.b, crystal.gamma, crystal.kind
    if a0 * b0 * math.sin(math.radians(g0)) < 1.5:
        return None
    two = kind in ("rectangular", "oblique")

    def lattice(s, r, dg):
        return a0 * s / math.sqrt(r), b0 * s * math.sqrt(r), g0 + dg

    # 1. coarse scan in Fourier space for every orientation (the sign of the direction does not matter there)
    scales = [round(0.84 + 0.02 * k, 2) for k in range(17)]
    ratios = [round(0.88 + 0.03 * k, 2) for k in range(9)]
    coarse = []
    for direction in DIRECTIONS:
        for mirror in (False, True):
            placement = (direction, mirror, 1)
            s, r, dg = 1.0, 1.0, 0.0
            s, score = scan(lambda v: comparison.coarse(*lattice(v, r, dg), placement), scales, 1.0)
            if two:
                r, score = scan(lambda v: comparison.coarse(*lattice(s, v, dg), placement), ratios, 1.0)
                if kind == "oblique":
                    dg, score = scan(lambda v: comparison.coarse(*lattice(s, r, v), placement), [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0], 0.0)
                s, score = scan(lambda v: comparison.coarse(*lattice(v, r, dg), placement), [round(s + 0.01 * k, 2) for k in range(-3, 4)], 1.0)
            coarse.append((score, direction, mirror, s, r, dg))
    if max(c[0] for c in coarse) <= -1.0:
        return None

    # 2. real space at half resolution: every orientation with both signs, with a local scan around the coarse values
    candidates = []
    for _, direction, mirror, s, r, dg in coarse:
        for sign in (1, -1):
            placement = (direction, mirror, sign)
            s_, r_, dg_ = s, r, dg
            s_, value = scan(lambda v: comparison.half_real(*lattice(v, r_, dg_), placement), [s + 0.01 * k for k in (-2, -1, 0, 1, 2)])
            if two:
                r_, value = scan(lambda v: comparison.half_real(*lattice(s_, v, dg_), placement), [r + 0.015 * k for k in (-2, -1, 0, 1, 2)])
            if kind == "oblique":
                dg_, value = scan(lambda v: comparison.half_real(*lattice(s_, r_, v), placement), [dg + 0.5 * k for k in (-2, -1, 0, 1, 2)])
            candidates.append((value, placement, s_, r_, dg_))
    candidates.sort(key=lambda c: -c[0])
    # hexagonal and square cells have one length, so one candidate is enough; otherwise close candidates are all refined
    chosen = candidates[:1]
    if two:
        # the best candidate of each of the three best lattice directions (mirrored and reversed copies of one direction
        # are often the same picture, and they would crowd out a different direction that fits equally well)
        for c in candidates[1:]:
            if len(chosen) < 3 and c[0] > candidates[0][0] - 0.05 and all(c[1][0] != d[1][0] for d in chosen):
                chosen.append(c)

    def refine(free, start, placement):
        ls, lr, dg_, tx, ty = start

        def unpack(u):
            if free == "one":
                return ls + 0.003 * u[0], lr, dg_, tx + 0.03 * u[1], ty + 0.03 * u[2]
            if free == "two":
                return ls + 0.003 * u[0], lr + 0.003 * u[1], dg_, tx + 0.03 * u[2], ty + 0.03 * u[3]
            return ls + 0.003 * u[0], lr + 0.003 * u[1], dg_ + 0.15 * u[2], tx + 0.03 * u[3], ty + 0.03 * u[4]

        def cost(u):
            p = unpack(u)
            if abs(p[0]) > 0.4 or abs(p[1]) > 0.4 or abs(p[2]) > 12:
                return 2.0
            return -comparison.real(*lattice(math.exp(p[0]), math.exp(p[1]), p[2]), placement, (p[3], p[4]))

        n = {"one": 3, "two": 4, "three": 5}[free]
        simplex = np.vstack([np.zeros(n)] + [1.5 * np.eye(n)[k] for k in range(n)])
        result = minimize(cost, np.zeros(n), method="Nelder-Mead",
                          options={"initial_simplex": simplex, "xatol": 0.03, "fatol": 1e-6, "maxfev": 150 * n})
        return unpack(result.x), -float(result.fun)

    free = {"hexagonal": "one", "square": "one", "rectangular": "two", "oblique": "three"}[kind]
    fits = []
    for _, placement, s, r, dg in chosen:
        # 3. finer scan of the scale (and of the ratio of b to a) in real space at full resolution, the shift searched each time
        def shifted(s_, r_, dg_):
            return comparison.best_shift(*lattice(s_, r_, dg_), placement)

        s, _ = scan(lambda v: shifted(v, r, dg)[0], [s + 0.004 * k for k in range(-2, 3)])
        if two:
            r, _ = scan(lambda v: shifted(s, v, dg)[0], [r + 0.006 * k for k in range(-2, 3)])
        if kind == "oblique":
            dg, _ = scan(lambda v: shifted(s, r, v)[0], [dg + 0.25 * k for k in range(-2, 3)])
        _, shift = shifted(s, r, dg)
        # 4. fine fit with a derivative-free optimizer; the units make one step matter about equally in every parameter
        params, value = refine(free, (math.log(s), math.log(r), dg, shift[0], shift[1]), placement)
        fits.append((value, params, placement))
    top = max(f[0] for f in fits)
    # among fits that agree equally well with the image, the one that changes the written lattice least is kept
    value, params, placement = min((f for f in fits if f[0] > top - 0.003),
                                   key=lambda f: abs(f[1][0]) + abs(f[1][1]) + abs(f[1][2]) / 50)
    freed = False
    if free != "three" and value < 0.93:
        params2, value2 = refine("three", params, placement)
        if value2 > value + 0.01:
            params, value, freed = params2, value2, True
    a, b, gamma = lattice(math.exp(params[0]), math.exp(params[1]), params[2])
    if kind in ("hexagonal", "square") and not freed:
        a = b = (a + b) / 2

    # agreement of the written structure, in the same placement
    written_real, written_shift = comparison.best_shift(a0, b0, g0, placement)
    before = comparison.template(a0, b0, g0, placement, written_shift)
    after = comparison.template(a, b, gamma, placement, (params[3], params[4]))
    return {
        "a": a, "b": b, "gamma": gamma, "real_after": value, "real_before": written_real,
        "fourier_before": correlation(fourier_block(before), comparison.block_full) if before is not None else -1.0,
        "fourier_after": correlation(fourier_block(after), comparison.block_full) if after is not None else -1.0,
        "placement": placement, "kind": kind, "all_free": freed or free == "three", "calls": comparison.calls,
        "candidates": len(fits),
    }


# ---------------------------------------------------------------- other cells

def repeats_within_cell(crystal, translation, tolerance=0.12):
    """True when moving every written atom by a fractional in-plane translation lands on an atom of the same element."""
    frac, numbers = crystal.frac, crystal.numbers
    scale = np.array([crystal.a, crystal.b, crystal.c])
    for position, number in zip(frac, numbers):
        target = position + np.array([translation[0], translation[1], 0.0])
        delta = frac[numbers == number] - target
        delta[:, :2] -= np.round(delta[:, :2])
        if np.abs(delta * scale).max(axis=1).min() > tolerance:
            return False
    return True


def other_cells(crystal, a, b, gamma):
    """Other cells that describe the fitted lattice: (description, a, b, gamma, number of atoms)."""
    n = len(crystal.elements)
    u, v = cell_vectors(a, b, gamma)
    cells = [("a and b exchanged", b, a, gamma, n),
             ("cell spanned by a+b and b-a", *cell_of(u + v, v - u), 2 * n),
             ("doubled along a", 2 * a, b, gamma, 2 * n),
             ("doubled along b", a, 2 * b, gamma, 2 * n),
             ("doubled along a and b", 2 * a, 2 * b, gamma, 4 * n)]
    half_a = repeats_within_cell(crystal, (0.5, 0.0))
    half_b = repeats_within_cell(crystal, (0.0, 0.5))
    centred = repeats_within_cell(crystal, (0.5, 0.5))
    if half_a:
        cells.append(("smaller cell, half of a", a / 2, b, gamma, n // 2))
    if half_b:
        cells.append(("smaller cell, half of b", a, b / 2, gamma, n // 2))
    if centred:
        cells.append(("smaller cell spanned by half of a+b and half of b-a", *cell_of((u + v) / 2, (v - u) / 2), n // 2))
    if half_a and half_b:
        cells.append(("smaller cell, half of a and half of b", a / 2, b / 2, gamma, n // 4))
    return cells


# ---------------------------------------------------------------- report

def number(x):
    return f"{x:g}" if float(x).is_integer() else f"{x}"


def signed(x, digits=2):
    text = f"{x:+.{digits}f}"
    return text.replace("-0.00", "+0.00") if digits == 2 else text.replace("-0.0", "+0.0")


def measured_lines(image):
    """The lines of text that give the lattice measured from the image alone, with the other cells that describe it."""
    try:
        m = measure_lattice(image)
    except Exception:
        m = None
    if m is None:
        return ["No lattice could be measured from the image alone."]
    lines = [f"Lattice measured from the image alone: a {m['a']:.2f}, b {m['b']:.2f}, gamma {m['gamma']:.1f}.",
             f"Agreement of the image with itself shifted by a and by b: {m['quality']:.3f}."]
    if m["quality"] < MEASURED_LOW_QUALITY:
        lines.append("This agreement is low; the measured lattice may be wrong.")
    lines.append("Other cells that describe the measured lattice:")
    seen = {(f"{m['a']:.2f}", f"{m['b']:.2f}", f"{m['gamma']:.1f}")}
    k = 0
    for name, a, b, gamma in m["cells"]:
        key = (f"{a:.2f}", f"{b:.2f}", f"{gamma:.1f}")
        if key in seen:  # the same numbers were already listed
            continue
        seen.add(key)
        k += 1
        lines.append(f"{k}. {name}: a {key[0]}, b {key[1]}, gamma {key[2]}.")
    return lines


def measured_text(image):
    return "\n".join(measured_lines(image))


def run_tool(image, text, formula=None, measured=None):
    """Compare a written structure with the observed image. Returns {'report': text, ...numbers...}.

    With measured=True (default: the switch MEASURED) the report also gives the lattice measured from the image alone.
    """
    image = np.asarray(image)
    measured = MEASURED if measured is None else measured
    lines = []
    out = {"usable": True, "parsed": True, "fitted": None}
    parsed = parse_structure(text)
    blank = float(image.std()) < BLANK_STD
    if blank:
        out["usable"] = False
        lines.append("The image is blank and gives no lattice information.")
    else:
        lines.append("The image is usable.")
    if parsed is None:
        out["parsed"] = False
        lines.append("The previous structure could not be read.")
        out["report"] = "\n".join(lines)
        return out
    crystal = Crystal(parsed)
    lines.append(f"Written lattice: a {crystal.a:.2f}, b {crystal.b:.2f}, gamma {number(crystal.gamma_written)}.")
    result = None
    if not blank:
        result = fit(Comparison(image, crystal))
        if result is None:
            lines.append("The written structure could not be simulated.")
    if result is not None:
        out["fitted"] = result
        a, b, gamma = result["a"], result["b"], result["gamma"]
        lines.append(f"Agreement of the written structure with the image: real space {result['real_before']:.3f}, "
                     f"Fourier space {result['fourier_before']:.3f}.")
        lines.append(f"Fitted lattice: a {a:.2f}, b {b:.2f}, gamma {gamma:.1f}.")
        lines.append(f"Agreement after the fit: real space {result['real_after']:.3f}, Fourier space {result['fourier_after']:.3f}.")
        change = f"Change from written to fitted: a {signed(round(a, 2) - crystal.a)}, b {signed(round(b, 2) - crystal.b)}"
        if result["all_free"]:
            change += f", gamma {signed(round(gamma, 1) - crystal.gamma_written, 1)}"
        lines.append(change + ".")
        lines.append(f"The fitted lattice is {lattice_type(a, b, gamma)}.")
        direction, mirror, sign = result["placement"]
        lines.append(f"Placement: the direction {DIRECTION_NAMES[direction]} of the written cell runs along the image rows"
                     f"{', reversed' if sign < 0 else ''}{', mirrored' if mirror else ''}.")
        if result["real_after"] < 0.9:
            lines.append("The fitted structure does not reproduce the image well; the atoms or the cell of the written structure may be wrong.")
    if formula:
        units = formula_units(crystal.elements, formula)
        count = f"The written structure has {len(crystal.elements)} atoms ({composition_text(crystal.elements)}), which "
        if units is None:
            lines.append(count + f"does not match the chemical formula {formula}.")
        else:
            lines.append(count + f"matches the chemical formula {formula} ({number(units)} formula unit{'s' if units != 1 else ''}).")
    if measured and not blank:
        lines.extend(measured_lines(image))
    if result is not None:
        lines.append("Other cells that describe the fitted lattice:")
        for k, (name, ca, cb, cg, atoms) in enumerate(other_cells(crystal, a, b, gamma)):
            lines.append(f"{k + 1}. {name}: a {ca:.2f}, b {cb:.2f}, gamma {cg:.1f}, {atoms} atoms.")
    if not blank:
        distances = repeat_distances(image)
        if distances:
            lines.append("Strongest repeat distances in the Fourier transform of the image (angstrom, direction in degrees, relative strength): "
                         + "; ".join(f"{d:.2f}, {angle:.0f}, {strength:.0f}" for d, angle, strength in distances) + ".")
    out["report"] = "\n".join(lines)
    return out


# ---------------------------------------------------------------- lattice measured from the image alone

MEASURE_BORDER = 0  # pixels left out along every edge (the smooth weights below already take care of the dimmer border)
MEASURE_TAPER = 32  # pixels at every edge of the interior over which the weight of a pixel falls smoothly to zero
MEASURE_MIN_OVERLAP = 40  # pixels; the longest shift along one image axis leaves an overlap this wide
MEASURE_MIN_AREA = 0.2  # a shift is used when the overlap it leaves is at least this part of the interior
MEASURE_MIN_LENGTH = 1.5  # angstrom; shorter repeat vectors are not looked for
MEASURE_MIN_PEAK = 0.3  # below this self-correlation no lattice is reported
MEASURE_PEAK_MARGIN = 0.12  # a peak counts as a repeat vector when it is within this margin of the highest peak
MEASURE_SUBLATTICE_GAP = 0.008  # a coarser lattice is taken when its points agree better than the others by this much
MEASURE_GAP_BY_MAX = 0  # 1: the best of the left-out points is compared instead of their mean
# The measured lengths of the training images are shorter than the lengths of the drawn cells by 0.044 percent on average
# (4,710 lengths, the same at every length), so the measured lengths are multiplied by this factor.
MEASURE_SCALE = 1.0
# the coarser lattices of two and three times the cell area: (p, q, r) for the vectors p*u + q*v and r*v
_SUBLATTICES = [(1, 0, 2), (1, 1, 2), (2, 0, 1), (1, 0, 3), (1, 1, 3), (1, 2, 3), (3, 0, 1)]
_SUBLATTICES_4 = [(1, 0, 4), (1, 1, 4), (1, 2, 4), (1, 3, 4), (2, 0, 2), (2, 1, 2), (4, 0, 1)]
MEASURE_INDEX_4 = 0  # 1: coarser lattices of four times the cell area are tried as well
_OVERLAP = {}


def self_correlation_map(image, border=None):
    """Correlation of the interior of the image with itself for every whole-pixel shift.

    Returns the map, the weight of every shift, and the longest shift along one axis (reach). The value at
    [dy + reach, dx + reach] is the weighted Pearson correlation between the interior and its copy shifted by (dy, dx).
    Each pixel has a weight that falls smoothly to zero over MEASURE_TAPER pixels at the edges of the interior, and a pair
    of pixels counts with the product of the two weights, so every shift is normalized by its own overlap and no atom
    enters or leaves the overlap abruptly when the shift changes. The weight of a shift is the sum of these products.
    """
    border = MEASURE_BORDER if border is None else border
    x = np.asarray(image, np.float64)
    x = x[border:x.shape[0] - border, border:x.shape[1] - border]
    n, size = x.shape[0], 512
    reach = n - MEASURE_MIN_OVERLAP
    key = (n, MEASURE_TAPER)
    if key not in _OVERLAP:
        profile = np.ones(n)
        if MEASURE_TAPER > 0:
            ramp = np.sin(0.5 * np.pi * (np.arange(MEASURE_TAPER) + 0.5) / MEASURE_TAPER) ** 2
            profile[:MEASURE_TAPER], profile[n - MEASURE_TAPER:] = ramp, ramp[::-1]
        w = np.outer(profile, profile)
        fw = sfft.rfft2(w, s=(size, size))
        c = size // 2
        count = sfft.fftshift(sfft.irfft2(np.conj(fw) * fw, s=(size, size)))[c - reach:c + reach + 1, c - reach:c + reach + 1]
        _OVERLAP[key] = (w, fw, np.maximum(count, 1e-9))
    w, fw, count = _OVERLAP[key]
    x = x - float((x * w).sum() / w.sum())
    fx, fxx = sfft.rfft2(x * w, s=(size, size)), sfft.rfft2(x * x * w, s=(size, size))

    def corr(f, g):
        full = sfft.fftshift(sfft.irfft2(np.conj(f) * g, s=(size, size)))
        c = size // 2
        return full[c - reach:c + reach + 1, c - reach:c + reach + 1]

    sxy, sx, sy, sxx, syy = corr(fx, fx), corr(fx, fw), corr(fw, fx), corr(fxx, fw), corr(fw, fxx)
    variance = np.maximum(sxx - sx * sx / count, 0) * np.maximum(syy - sy * sy / count, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        cc = np.where(variance > 1e-9, (sxy - sx * sy / count) / np.sqrt(np.maximum(variance, 1e-9)), 0.0)
    return cc, count, reach


def _reduce(u, v):
    """Gauss reduction of two in-plane vectors to the shortest pair, the first one the shorter."""
    u, v = np.array(u, float), np.array(v, float)
    for _ in range(100):
        if u @ u > v @ v:
            u, v = v, u
        k = round(float(u @ v) / float(u @ u))
        if k == 0:
            break
        v = v - k * u
    return u, v


def measured_cells(a, b, gamma):
    """Other cells that describe a lattice measured from the image: (description, a, b, gamma)."""
    u, v = cell_vectors(a, b, gamma)
    la, lb, angle = cell_of(u + v, v - u)
    cells = [("a and b exchanged", b, a, gamma),
             ("cell spanned by a+b and b-a", la, lb, angle),
             ("cell spanned by b-a and a+b", lb, la, angle),
             ("doubled along a", 2 * a, b, gamma),
             ("doubled along b", a, 2 * b, gamma),
             ("doubled along b, a and b exchanged", 2 * b, a, gamma),
             ("doubled along a and b", 2 * a, 2 * b, gamma),
             ("doubled along a and b, a and b exchanged", 2 * b, 2 * a, gamma)]
    # a lattice whose shortest cell is not rectangular can still have a rectangular cell of twice the area
    for name, other, p, q in (("a and a+2b", "a+2b and a", u, u + 2 * v), ("a and 2b-a", "2b-a and a", u, 2 * v - u)):
        la, lb, angle = cell_of(p, q)
        if abs(angle - 90) < 0.5 and abs(a - b) > 0.02:
            cells.append((f"rectangular cell spanned by {name}", la, lb, 90.0))
            cells.append((f"rectangular cell spanned by {other}", lb, la, 90.0))
    return cells


def measure_lattice(image):
    """The lattice of the image, measured from the image alone (its correlation with itself under shifts).

    Returns None when the image is blank or shows no repeat in two directions, else a dictionary with a, b (angstrom,
    a the shorter), gamma (degrees, between 90 and 120), quality (the mean correlation of the image with itself shifted
    by a and by b), the two vectors in pixels (row, column), and the other cells that describe the same lattice.
    """
    from scipy.ndimage import map_coordinates
    image = np.asarray(image)
    if float(image.std()) < BLANK_STD:
        return None
    cc, weight, reach = self_correlation_map(image)
    enough = MEASURE_MIN_AREA * float(weight[reach, reach])
    rows, cols = np.mgrid[-reach:reach + 1, -reach:reach + 1]
    radius = np.hypot(rows, cols)
    peaks = (cc == maximum_filter(cc, size=9)) & (radius >= MEASURE_MIN_LENGTH / PX) & (np.abs(rows) < reach) & (np.abs(cols) < reach)
    peaks &= weight >= 0.5 * enough
    peaks &= (cols > 0) | ((cols == 0) & (rows > 0))
    found = [(float(cc[r, k]), int(rows[r, k]), int(cols[r, k])) for r, k in zip(*np.nonzero(peaks))]
    if not found:
        return None
    top = max(f[0] for f in found)
    if top < MEASURE_MIN_PEAK:
        return None
    vectors = sorted((np.array([row, col], float) for value, row, col in found if value >= top - MEASURE_PEAK_MARGIN),
                     key=lambda d: float(d @ d))
    first = vectors[0]
    second = None
    for d in vectors[1:]:
        if abs(first[0] * d[1] - first[1] * d[0]) > 0.17 * math.sqrt(float(first @ first) * float(d @ d)):  # more than 10 degrees apart
            second = d
            break
    if second is None:
        return None
    u, v = _reduce(first, second)

    def weight_at(shifts):
        return map_coordinates(weight, np.array(shifts).T + reach, order=1, mode="nearest")

    def points(u, v):
        """The lattice points m*u + n*v (one of each pair d, -d) whose shift leaves a large enough overlap."""
        out = []
        for m in range(-12, 13):
            for n in range(0, 13):
                if n == 0 and m <= 0:
                    continue
                d = m * u + n * v
                if abs(d[0]) < reach - 1 and abs(d[1]) < reach - 1 and float(weight_at([d])[0]) >= enough:
                    out.append((m, n))
        return out

    def value_at(shifts):
        return map_coordinates(cc, np.array(shifts).T + reach, order=3, mode="nearest")

    def refine(u, v):
        """All lattice points with a large enough overlap are used together, so that long shifts sharpen the two vectors."""
        combos = points(u, v)
        if len(combos) < 2:
            return u, v, len(combos)

        def cost(p):
            shifts = np.array([m * p[:2] + n * p[2:] for m, n in combos])
            inside = (np.abs(shifts) < reach - 1).all(axis=1)
            if not inside.any():
                return 1.0
            weights = weight_at(shifts[inside])
            return -float((value_at(shifts[inside]) * weights).sum() / max(float(weights.sum()), 1e-9))

        start = np.concatenate([u, v])
        simplex = np.vstack([start] + [start + 0.7 * np.eye(4)[k] for k in range(4)])
        result = minimize(cost, start, method="Nelder-Mead", options={"initial_simplex": simplex, "xatol": 0.005, "fatol": 1e-7, "maxfev": 600})
        return result.x[:2], result.x[2:], len(combos)

    u, v, count = refine(u, v)
    # the peaks of a lattice that is finer than the true one are not all equally high: take a coarser lattice when its
    # two shortest vectors agree clearly better than the points of the finer lattice that it leaves out. Only left-out
    # points that are no longer than those two vectors are compared, because the correlation falls with the length of
    # the shift; a longer shift that still agrees better is then a sign that the shorter one is not a true repeat.
    for _ in range(4):
        u, v = _reduce(u, v)
        combos = points(u, v)
        if len(combos) < 3:
            break
        shifts = [m * u + n * v for m, n in combos]
        values = value_at(shifts)
        lengths = np.array([float(np.hypot(*d)) for d in shifts])
        best = None
        for p, q, r in _SUBLATTICES + (_SUBLATTICES_4 if MEASURE_INDEX_4 else []):
            inside = np.array([m % p == 0 and (n - (m // p) * q) % r == 0 for m, n in combos])
            cu, cv = _reduce(p * u + q * v, r * v)
            basis = [k for k, d in enumerate(shifts) if inside[k] and min(np.abs(d - w).max() for w in (cu, -cu, cv, -cv)) < 1e-6]
            if len(basis) < 2:  # both shortest vectors of the coarser lattice must be usable shifts
                continue
            left_out = (~inside) & (lengths <= lengths[basis].max() + 1e-6)
            if left_out.sum() < 1:
                continue
            gap = float(values[basis].mean() - values[left_out].max()) if MEASURE_GAP_BY_MAX else float(values[basis].mean() - values[left_out].mean())
            if gap > MEASURE_SUBLATTICE_GAP and (best is None or gap > best[0]):
                best = (gap, p, q, r)
        if best is None:
            break
        _, p, q, r = best
        u, v = p * u + q * v, r * v
        u, v, count = refine(*_reduce(u, v))
    u, v = _reduce(u, v)
    if float(u @ v) > 0:  # the angle is given between 90 and 120 degrees
        v = -v
    quality = float(value_at([u, v]).mean())
    a, b, gamma = cell_of(u * PX * MEASURE_SCALE, v * PX * MEASURE_SCALE)
    return {"a": a, "b": b, "gamma": gamma, "quality": quality, "top": top, "u": u.tolist(), "v": v.tolist(),
            "points": count, "cells": measured_cells(a, b, gamma)}
