import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from utils import (
    load_default_image,
    load_sar_image,
    add_noise,
    wavelet_decompose,
    wavelet_reconstruct,
    get_level_images
)
from bayesian_denoiser import bayesian_denoising
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim
from PIL import Image
import io

st.set_page_config(page_title="Smart Image Cleaner", layout="wide")
st.title("🧠 Smart Image Cleaner")
st.subheader("Satellite and Medical Images Denoising with Wavelets")
#st.markdown("# Smart Image Cleaner")


# Sidebar controls
image_choice = st.sidebar.selectbox("Choose Image", ["Default (Camera)", "SAR Benchmark"])
uploaded_file = st.sidebar.file_uploader("📤 Upload grayscale image (PNG/JPG)", type=["png", "jpg", "jpeg"])
noise_var = st.sidebar.slider("Noise Variance", 0.001, 0.1, 0.01, step=0.001)
wavelet = st.sidebar.selectbox("Wavelet", ["db1", "db2", "sym4", "haar"])
level = st.sidebar.slider("Wavelet Decomposition Level", 1, 4, 2)
inference_steps = st.sidebar.slider("Pyro Inference Steps", 500, 3000, 1500, step=100)

# Load image (uploaded, SAR, or default)
if uploaded_file is not None:
    uploaded_img = Image.open(uploaded_file).convert("L")
    img = np.asarray(uploaded_img) / 255.0
elif image_choice == "SAR Benchmark":
    img = load_sar_image()
else:
    img = load_default_image()

# Add noise
noisy = add_noise(img, var=noise_var)

# Decompose
coeff_arr, slices = wavelet_decompose(noisy, wavelet=wavelet, level=level)

# 1/f prior
def create_1_f_array(shape):
    fy = np.fft.fftfreq(shape[0])
    fx = np.fft.fftfreq(shape[1])
    freq = np.sqrt(np.add.outer(fy**2, fx**2))
    freq[0, 0] = 1  # avoid division by zero
    return 1. / freq

freqs = create_1_f_array(coeff_arr.shape)

# Bayesian denoising
with st.spinner("Running Bayesian inference with Pyro..."):
    denoised_coeffs = bayesian_denoising(
        coeff_arr.flatten(),
        freqs.flatten(),
        noise_sigma=np.sqrt(noise_var),
        steps=inference_steps
    )
    denoised_coeffs_reshaped = denoised_coeffs.reshape(coeff_arr.shape)
    restored = wavelet_reconstruct(denoised_coeffs_reshaped, slices, wavelet=wavelet)

# Metrics
psnr_noisy = psnr(img, noisy, data_range=1.0)
psnr_denoised = psnr(img, restored, data_range=1.0)

ssim_noisy = ssim(img, noisy, data_range=1.0)
ssim_denoised = ssim(img, restored, data_range=1.0)

st.sidebar.markdown("### 📊 Denoising Metrics")
st.sidebar.write(f"**PSNR (Noisy):** {psnr_noisy:.2f} dB")
st.sidebar.write(f"**PSNR (Denoised):** {psnr_denoised:.2f} dB")
st.sidebar.write(f"**SSIM (Noisy):** {ssim_noisy:.3f}")
st.sidebar.write(f"**SSIM (Denoised):** {ssim_denoised:.3f}")

# Show results
col1, col2, col3 = st.columns(3)
col1.image(img, caption="Original", use_container_width=True, clamp=True)
col2.image(noisy, caption="Noisy", use_container_width=True, clamp=True)
col3.image(np.clip(restored, 0, 1), caption="Denoised", use_container_width=True, clamp=True)

# Download buttons
def convert_array_to_image(arr):
    return Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8))

noisy_img_pil = convert_array_to_image(noisy)
denoised_img_pil = convert_array_to_image(restored)

buf_noisy = io.BytesIO()
noisy_img_pil.save(buf_noisy, format="PNG")

buf_denoised = io.BytesIO()
denoised_img_pil.save(buf_denoised, format="PNG")

st.download_button("⬇️ Download Noisy Image", data=buf_noisy.getvalue(), file_name="noisy.png", mime="image/png")
st.download_button("⬇️ Download Denoised Image", data=buf_denoised.getvalue(), file_name="denoised.png", mime="image/png")

# Wavelet visualization slider
level_imgs = get_level_images(coeff_arr, slices, wavelet)
max_lvls = len(level_imgs)
sel_lvl = st.slider("🔍 Visualize Wavelet Approximation Level", 1, max_lvls, 1)
st.image(level_imgs[sel_lvl - 1], caption=f"Wavelet Level {sel_lvl} Approximation", use_container_width=True, clamp=True)
