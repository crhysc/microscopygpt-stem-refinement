"""Vectorized numpy equivalent of the jarvis code path from the surface slab to the raw simulated array.

It reproduces, in the same atom order, what these calls do in vision_dataset.py:
get_supercell_dims(surf, 150) -> make_supercell_matrix -> crop_square(csize=50) ->
STEMConv.simulate_surface(px_scale=0.05, output_size=[256, 256]).
validate_fast_chain.py checks it against the jarvis code path.
"""
import numpy as np
import scipy.fft as sfft
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter
from scipy.special import ndtr

CELL_SIZE = 50.0


def probe_kernel(m, px_scale, gaussian_width=0.5, lorentzian_width=0.5, intensity_ratio=0.5, nbins=100):
    x = np.fft.fftfreq(m) * m * px_scale
    r = np.sqrt(x[:, None] ** 2 + x[None] ** 2)
    xs = np.linspace(0, 4 * lorentzian_width, nbins)
    g = np.exp(-(xs**2) / (2 * gaussian_width**2))
    lz = lorentzian_width / 2 / (np.pi * (xs**2 + (lorentzian_width / 2) ** 2)) / (2 / (np.pi * lorentzian_width))
    profile = g + intensity_ratio * lz
    profile /= profile.max()
    return interp1d(xs, profile, fill_value=0, bounds_error=False)(r)


_KCACHE = {}


def kernel_fft(m, px_scale, **kw):
    key = (m, px_scale, tuple(sorted(kw.items())))
    if key not in _KCACHE:
        _KCACHE[key] = sfft.rfft2(probe_kernel(m, px_scale, **kw))
    return _KCACHE[key]


def cropped_positions(lat, cart, numbers):
    """Return xy positions (centred on the centroid of the cropped 50 angstrom patch) and atomic numbers, in chain order."""
    lat = np.asarray(lat, float); cart = np.asarray(cart, float); numbers = np.asarray(numbers)
    a = round(float(np.sqrt((lat[0] ** 2).sum())), 6); b = round(float(np.sqrt((lat[1] ** 2).sum())), 6)
    d1 = int(float(CELL_SIZE * 3) / a) + 1; d2 = int(float(CELL_SIZE * 3) / b) + 1
    ii, jj = np.meshgrid(np.arange(d1), np.arange(d2), indexing="ij")
    shifts = ii.reshape(-1, 1) * lat[0, :2][None] + jj.reshape(-1, 1) * lat[1, :2][None]  # (d1*d2, 2)
    xy = (cart[:, None, :2] + shifts[None]).reshape(-1, 2)  # site outer, lattice point inner
    z = np.repeat(numbers, d1 * d2)
    # crop_square: centre the supercell on its fractional centroid (equal to the Cartesian centroid), keep |x|,|y| <= 25
    xy = xy - xy.mean(axis=0)
    sz = CELL_SIZE / 2
    keep = (xy[:, 0] <= sz) & (xy[:, 0] >= -sz) & (xy[:, 1] <= sz) & (xy[:, 1] >= -sz)
    xy = xy[keep]; z = z[keep]
    if len(xy) == 0:
        return xy, z
    # center_around_origin([0.5,0.5,0.5]) then centroid subtraction in simulate_surface
    xy = xy - xy.mean(axis=0)
    return xy, z


def deposit(atom_px, numbers, m, power_factor):
    """Bilinear deposit with the same fancy-index '+=' semantics as STEMConv.superpose_deltas (duplicates: last one wins)."""
    array = np.zeros((m, m))
    for number in np.unique(numbers):
        p = atom_px[numbers == number]
        temp = np.zeros((m, m))
        rounded = np.floor(p).astype(np.int32)
        rows, cols = rounded[:, 0], rounded[:, 1]
        temp[rows, cols] += (1 - (p[:, 0] - rows)) * (1 - (p[:, 1] - cols))
        temp[(rows + 1) % m, cols] += (p[:, 0] - rows) * (1 - (p[:, 1] - cols))
        temp[rows, (cols + 1) % m] += (1 - (p[:, 0] - rows)) * (p[:, 1] - cols)
        temp[(rows + 1) % m, (cols + 1) % m] += (rows - p[:, 0]) * (cols - p[:, 1])
        array += temp * float(number) ** power_factor
    return array


def render_raw(xy, numbers, n_px=256, px_scale=0.05, margin=None, eps=0.6, power_factor=1.7, **probe_kw):
    """Raw simulated array for a field of view of n_px pixels centred on the centroid of xy.

    With n_px=256, eps=0.6 and margin=None (the original int(ceil(5/px_scale))) this is the original image.
    """
    if margin is None:
        margin = int(np.ceil(5 / px_scale))
    m = n_px + 2 * margin
    view = px_scale * (n_px - 1)
    if len(xy) == 0:
        return np.zeros((n_px, n_px))
    pos = xy + view / 2
    in_view = (pos[:, 0] > -eps) & (pos[:, 0] < view + eps) & (pos[:, 1] > -eps) & (pos[:, 1] < view + eps)
    # the original loops over np.unique of ALL atomic numbers; species without atoms in view add zero
    array = deposit(pos[in_view] / px_scale + margin, numbers[in_view], m, power_factor)
    out = sfft.irfft2(sfft.rfft2(array) * kernel_fft(m, px_scale, **probe_kw), s=(m, m))
    return out[margin:-margin, margin:-margin]


def render_wide_raw(xy, numbers, n_wide=512, px_scale=0.05, margin=64, power_factor=1.7, **probe_kw):
    """Larger field of view with the same centre pixel grid as the 256 pixel image; atoms up to 2.5 angstrom outside are included."""
    off = (n_wide - 256) // 2
    m = n_wide + 2 * margin
    view256 = px_scale * 255
    pos = xy + view256 / 2 + off * px_scale
    lim = px_scale * (n_wide - 1)
    eps = 2.5
    in_view = (pos[:, 0] > -eps) & (pos[:, 0] < lim + eps) & (pos[:, 1] > -eps) & (pos[:, 1] < lim + eps)
    array = deposit(pos[in_view] / px_scale + margin, numbers[in_view], m, power_factor)
    out = sfft.irfft2(sfft.rfft2(array) * kernel_fft(m, px_scale, **probe_kw), s=(m, m))
    return out[margin:-margin, margin:-margin]


def normalize_uint8(array):
    with np.errstate(invalid="ignore", divide="ignore"):
        v = 255 * (array - np.min(array)) / (np.max(array) - np.min(array))
    v = np.where(np.isfinite(v), v, 0.0)  # the original casts NaN to uint8, which gives 0 on x86
    return v.astype("uint8")


def add_noise(image_uint8, var, rng):
    image = image_uint8.astype(np.float64) / 255.0
    out = np.clip(image + rng.normal(0.0, var**0.5, image.shape), 0.0, 1.0)
    return (255 * out).astype("uint8")


def finish(array, noise_var=None, rng=None, sigma=1):
    img = normalize_uint8(array)
    if noise_var is not None:
        img = add_noise(img, noise_var, rng)
    if sigma is not None:
        img = gaussian_filter(img, sigma=sigma)
    return img


def expected_noisy(image_uint8, var=0.02, sigma=1):
    """Mean over the noise of clip(x + N(0, var), 0, 1) * 255, followed by a float Gaussian blur."""
    x = image_uint8.astype(np.float64) / 255.0
    s = var**0.5
    lo = -x / s; hi = (1 - x) / s
    pdf = lambda t: np.exp(-0.5 * t * t) / np.sqrt(2 * np.pi)
    e = x * (ndtr(hi) - ndtr(lo)) + s * (pdf(lo) - pdf(hi)) + (1 - ndtr(hi))
    e = 255 * e
    return gaussian_filter(e, sigma=sigma) if sigma is not None else e


def ncc(a, b):
    a = np.asarray(a, np.float64).ravel(); b = np.asarray(b, np.float64).ravel()
    a = a - a.mean(); b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else float("nan")


class TemplateMatcher:
    """Normalized cross-correlation of the interior of a 256 pixel target image against a wider candidate image, over integer shifts."""

    def __init__(self, target, n_wide=512, inset=40):
        t = np.asarray(target, np.float64)[inset:256 - inset, inset:256 - inset]
        self.n = t.shape[0]; self.n_wide = n_wide
        self.t0 = t - t.mean()
        self.tnorm = np.sqrt((self.t0**2).sum())
        pad = np.zeros((n_wide, n_wide)); pad[: self.n, : self.n] = self.t0
        self.ft = np.conj(sfft.rfft2(pad))
        self.zero = (n_wide - 256) // 2 + inset  # index of zero shift
        self.nvalid = n_wide - self.n + 1

    def match(self, wide):
        w = np.asarray(wide, np.float64)
        num = sfft.irfft2(sfft.rfft2(w) * self.ft, s=w.shape)[: self.nvalid, : self.nvalid]
        c1 = np.pad(np.cumsum(np.cumsum(w, 0), 1), ((1, 0), (1, 0)))
        c2 = np.pad(np.cumsum(np.cumsum(w * w, 0), 1), ((1, 0), (1, 0)))
        n = self.n
        s1 = c1[n:, n:] - c1[:-n, n:] - c1[n:, :-n] + c1[:-n, :-n]
        s2 = c2[n:, n:] - c2[:-n, n:] - c2[n:, :-n] + c2[:-n, :-n]
        var = np.maximum(s2 - s1 * s1 / (n * n), 0)
        den = np.sqrt(var) * self.tnorm
        with np.errstate(invalid="ignore", divide="ignore"):
            cc = np.where(den > 1e-9, num / den, 0.0)
        k = int(np.argmax(cc)); i, j = divmod(k, cc.shape[1])
        # sub-pixel estimate of the peak height: one parabola per axis through the peak and its two neighbours
        refined = float(cc[i, j])
        for lo, hi in ((cc[i - 1, j] if i > 0 else None, cc[i + 1, j] if i + 1 < cc.shape[0] else None),
                       (cc[i, j - 1] if j > 0 else None, cc[i, j + 1] if j + 1 < cc.shape[1] else None)):
            if lo is not None and hi is not None:
                curv = lo - 2 * cc[i, j] + hi
                if curv < 0:
                    refined += -((lo - hi) ** 2) / (8 * curv)
        self.last_refined = refined
        return float(cc[i, j]), i - self.zero, j - self.zero, float(cc[self.zero, self.zero])
