import numpy as np
from skimage import data, io, img_as_float
from skimage.util import random_noise
import pywt
import os

def load_sar_image():
    sar_path = os.path.join("assets", "sar_image.png")
    img = io.imread(sar_path, as_gray=True)
    return img_as_float(img)

def load_default_image():
    return img_as_float(data.camera())

def add_noise(img, var=0.01):
    return random_noise(img, mode='gaussian', var=var)

def wavelet_decompose(img, wavelet='db2', level=2):
    coeffs = pywt.wavedec2(img, wavelet=wavelet, level=level)
    coeff_array, coeff_slices = pywt.coeffs_to_array(coeffs)
    return coeff_array, coeff_slices

def wavelet_reconstruct(coeff_array, coeff_slices, wavelet='db2'):
    coeffs_from_arr = pywt.array_to_coeffs(coeff_array, coeff_slices, output_format='wavedec2')
    return pywt.waverec2(coeffs_from_arr, wavelet=wavelet)
