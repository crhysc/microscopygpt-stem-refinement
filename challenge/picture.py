"""The picture given to the model: the STEM image on the left and the central part of its Fourier transform on the right."""
import os

import numpy as np
from PIL import Image

# with STEM_EXACT_INPUT=1 the picture is the image of the dataset as it is, without the Fourier panel
EXACT = os.environ.get("STEM_EXACT_INPUT", "0") == "1"

_HANN = np.outer(np.hanning(256), np.hanning(256))


def fourier_panel(image):
    """256 by 256 uint8 panel of the Fourier transform magnitude of a 256 by 256 uint8 STEM image.

    The mean is subtracted, a two-dimensional Hann window is applied, the image is padded with zeros to
    1024 by 1024, and the central 128 by 128 block of the magnitude (every repeat distance longer than
    0.8 angstrom at 0.05 angstrom per pixel) is square-rooted, scaled to a maximum of 255, and enlarged
    to 256 by 256 with bicubic interpolation.
    """
    x = np.asarray(image, np.float64)
    x = (x - x.mean()) * _HANN
    magnitude = np.abs(np.fft.fftshift(np.fft.fft2(x, s=(1024, 1024))))
    block = np.sqrt(magnitude[512 - 64:512 + 64, 512 - 64:512 + 64])
    top = block.max()
    block = 255.0 * block / top if top > 1e-9 else np.zeros_like(block)
    return np.asarray(Image.fromarray(block.astype(np.uint8)).resize((256, 256), Image.BICUBIC))


def build_picture(image):
    """RGB picture, 512 wide and 256 high, from a 256 by 256 uint8 STEM image."""
    image = np.asarray(image, np.uint8)
    if EXACT:
        return Image.fromarray(image).convert("RGB")
    both = np.concatenate([image, fourier_panel(image)], axis=1)
    return Image.fromarray(both).convert("RGB")
