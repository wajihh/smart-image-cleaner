import numpy as np
from skimage import data, io, img_as_float
from skimage.util import random_noise
import pywt
import os

def load_default_image():
    """Loads the standard grayscale camera image"""
    return img_as_float(data.camera())

def load_sar_image():
    """Loads a SAR benchmark image from assets folder"""
    sar_path = os.path.join("assets", "sar_image.png")
    if os.path.exists(sar_path):
        img = io.imread(sar_path, as_gray=True)
        return img_as_float(img)
    else:
        raise FileNotFoundError("SAR image not found in assets/ folder.")

def add_noise(img, var=0.01):
    """Adds Gaussian noise to an image"""
    return random_noise(img, mode='gaussian', var=var)

def wavelet_decompose(img, wavelet='db2', level=2):
    """Performs wavelet decomposition and returns coefficient array and slices"""
    coeffs = pywt.wavedec2(img, wavelet=wavelet, level=level)
    coeff_array, coeff_slices = pywt.coeffs_to_array(coeffs)
    return coeff_array, coeff_slices

def wavelet_reconstruct(coeff_array, coeff_slices, wavelet='db2'):
    """Reconstructs image from wavelet coefficients"""
    coeffs_from_arr = pywt.array_to_coeffs(coeff_array, coeff_slices, output_format='wavedec2')
    return pywt.waverec2(coeffs_from_arr, wavelet=wavelet)

def get_level_images(coeffs, slices, wavelet):
    """Returns a list of partial reconstructions at each wavelet level"""
    images = []
    for lvl in range(1, len(slices)):
        partial = coeffs.copy()
        for i in range(lvl + 1, len(slices)):
            sl = slices[i]
            if isinstance(sl, tuple) and len(sl) == 2:
                partial[sl[0], sl[1]] = 0
        img = wavelet_reconstruct(partial, slices, wavelet)
        images.append(np.clip(img, 0, 1))
    return images



