"""Reproduction of the image-generation chain of atomgpt/inverse_models/vision_dataset.py.

STEMConv below is copied verbatim (simulate_surface and superpose_deltas) from
vision_dataset.py (atomgpt, branch main), because atomgpt is not installed.
The post-processing functions reproduce STEMDatasetGenerator.generate_dataset and
add_artifacts. skimage.util.random_noise(image, mode="gaussian", var=var) is
re-implemented with numpy: it converts uint8 to float in [0, 1] by dividing by 255,
adds normal noise with mean 0 and standard deviation sqrt(var), and clips to [0, 1].
"""
import numpy as np
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter
from typing import List
from jarvis.core.atoms import Atoms, get_supercell_dims, crop_square
from jarvis.core.utils import gaussian
from jarvis.core.utils import lorentzian2 as lorentzian
from jarvis.analysis.defects.surface import Surface


class STEMConv(object):
    """Module to simulate STEM images using convoltuin approximation."""

    def __init__(
        self,
        atoms=None,
        output_size=[50, 50],
        power_factor=1.7,
        gaussian_width=0.5,
        lorentzian_width=0.5,
        intensity_ratio=0.5,
        nbins=100,
        tol=0.5,
        crop=False,
    ):
        self.atoms = atoms
        self.output_size = output_size
        self.power_factor = power_factor
        self.gaussian_width = gaussian_width
        self.lorentzian_width = lorentzian_width
        self.intensity_ratio = intensity_ratio
        self.nbins = nbins
        self.tol = tol
        self.crop = crop

    def superpose_deltas(self, positions, array):
        """Superpose deltas."""
        z = 0
        shape = array.shape[-2:]
        rounded = np.floor(positions).astype(np.int32)
        rows, cols = rounded[:, 0], rounded[:, 1]

        array[z, rows, cols] += (1 - (positions[:, 0] - rows)) * (
            1 - (positions[:, 1] - cols)
        )
        array[z, (rows + 1) % shape[0], cols] += (positions[:, 0] - rows) * (
            1 - (positions[:, 1] - cols)
        )
        array[z, rows, (cols + 1) % shape[1]] += (
            1 - (positions[:, 0] - rows)
        ) * (positions[:, 1] - cols)
        array[z, (rows + 1) % shape[0], (cols + 1) % shape[1]] += (
            rows - positions[:, 0]
        ) * (cols - positions[:, 1])
        return array

    def simulate_surface(
        self,
        atoms: Atoms,
        px_scale: float = 0.2,
        eps: float = 0.6,
        rot: float = 0,
        shift: List = [0, 0],
    ):
        shift = np.squeeze(shift)
        output_px = np.squeeze(self.output_size)  # px

        # field of view size in angstroms
        view_size = px_scale * (output_px - 1)

        # construct a supercell grid big enough to fill the field of view
        cell_extent = atoms.lattice.abc[0:2]  # np.diag(atoms.lattice_mat)[:2]

        cells = ((view_size // cell_extent) + 1).astype(int)
        atoms = atoms.make_supercell_matrix((3 * cells[0], 3 * cells[1], 1))

        x = np.fft.fftfreq(output_px[0]) * output_px[0] * px_scale
        y = np.fft.fftfreq(output_px[1]) * output_px[1] * px_scale
        r = np.sqrt(x[:, None] ** 2 + y[None] ** 2)

        x = np.linspace(0, 4 * self.lorentzian_width, self.nbins)
        profile = gaussian(
            x, self.gaussian_width
        ) + self.intensity_ratio * lorentzian(x, self.lorentzian_width)
        profile /= profile.max()
        f = interp1d(x, profile, fill_value=0, bounds_error=False)
        intensity = f(r)

        margin = int(np.ceil(5 / px_scale))  # int like 20
        intensity = np.fft.fftshift(intensity)
        intensity = np.pad(intensity, (margin, margin))
        intensity = np.fft.fftshift(intensity)

        centroid = np.mean(atoms.cart_coords[:, :2], axis=0)
        pos = atoms.cart_coords[:, :2] - centroid

        if rot != 0:
            rot = np.radians(rot)
            R = np.array(
                [[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]]
            )
            pos = pos @ R

        pos += view_size / 2
        pos += shift

        in_view = (
            (pos[:, 0] > -eps)
            & (pos[:, 0] < view_size[0] + eps)
            & (pos[:, 1] > -eps)
            & (pos[:, 1] < view_size[1] + eps)
        )
        numbers = np.array(atoms.atomic_numbers)
        atom_px = pos / px_scale  # AA / (AA/px) -> px
        render = in_view
        numbers_render = numbers[render]
        atom_px_render = atom_px[render] + margin

        array = np.zeros((1,) + intensity.shape)  # adding extra 1
        mask = np.zeros((1,) + intensity.shape)
        for number in np.unique(np.array(atoms.atomic_numbers)):
            temp = np.zeros((1,) + intensity.shape)
            temp = self.superpose_deltas(
                atom_px_render[numbers_render == number], temp
            )
            array += temp * number**self.power_factor
            temp = np.where(temp > 0, number, temp)
            mask += temp[0]

        array = np.fft.ifft2(np.fft.fft2(array) * np.fft.fft2(intensity)).real

        sel = slice(margin, -margin)
        array = array[0, sel, sel]
        mask = mask[0, sel, sel]
        atom_px = pos[in_view] / px_scale
        numbers = numbers[in_view]
        return array, mask, atom_px, numbers


# ---------------------------------------------------------------- chain steps
CELL_SIZE = 50
PX_SCALE = 0.05
OUTPUT_SIZE = [256, 256]
POWER_FACTOR = 1.7


def make_surf(atoms):
    """atoms (original C2DB cell) -> conventional cell -> (0 0 1) surface, as in generate_dataset."""
    cvn_atoms = atoms.get_conventional_atoms
    surf = (
        Surface(atoms=cvn_atoms, indices=[0, 0, 1], layers=1, vacuum=18)
        .make_surface()
        .center_around_origin()
    )
    return cvn_atoms, surf


def simulate_from_surf_jarvis(surf, power_factor=POWER_FACTOR, px_scale=PX_SCALE, **conv_kwargs):
    """Exact jarvis code path from the surface slab to the raw simulated array."""
    dims = get_supercell_dims(atoms=surf, enforce_c_size=1 * CELL_SIZE * 3)
    dims[2] = 1
    supercell = surf.make_supercell_matrix(dims)
    cropped_atoms = crop_square(supercell, csize=CELL_SIZE * 1)
    return STEMConv(power_factor=power_factor, output_size=OUTPUT_SIZE, **conv_kwargs).simulate_surface(
        cropped_atoms, px_scale=px_scale
    )[0]


def normalize_uint8(array):
    return (255 * (array - np.min(array)) / (np.max(array) - np.min(array))).astype("uint8")


def add_noise(image_uint8, var, rng):
    """numpy equivalent of skimage.util.random_noise(image, mode='gaussian', var=var) followed by (255*image).astype('uint8')."""
    image = image_uint8.astype(np.float64) / 255.0
    out = image + rng.normal(0.0, var**0.5, image.shape)
    out = np.clip(out, 0.0, 1.0)
    return (255 * out).astype("uint8")


def blur(image_uint8, sigma=1):
    """scipy.ndimage.gaussian_filter on the uint8 array, exactly as add_artifacts does (output stays uint8)."""
    return gaussian_filter(image_uint8, sigma=sigma)


def finish(array, noise_var=None, rng=None, sigma=1):
    img = normalize_uint8(array)
    if noise_var is not None:
        img = add_noise(img, noise_var, rng)
    if sigma is not None:
        img = blur(img, sigma)
    return img


def ncc(a, b):
    a = a.astype(np.float64).ravel(); b = b.astype(np.float64).ravel()
    a = a - a.mean(); b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else float("nan")
