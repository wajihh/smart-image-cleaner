# 🧠 Smart Image Cleaner

Welcome to the **Bayesian Wavelet Denoising** project — a complete, production-ready Streamlit application showcasing advanced denoising techniques using **wavelets** and **Bayesian inference** (Pyro), deployable on **Hugging Face Spaces** or **Streamlit Cloud**.

---

## 🔍 Project Summary

This project demonstrates **Bayesian image denoising** in the **wavelet domain** using a **1/f prior**, implemented with [Pyro](https://pyro.ai/) — a probabilistic programming library. The app is wrapped in an intuitive **Streamlit GUI**, allowing users to:

* Upload grayscale images (camera, SAR, or custom)
* Add Gaussian noise
* Run Bayesian wavelet denoising
* Visualize and compare results (original, noisy, denoised)
* Analyze PSNR/SSIM performance metrics
* Download output images
* Explore wavelet decomposition levels interactively

---

## 🧰 Tech Stack

| Component    | Description                     |
| ------------ | ------------------------------- |
| Python       | Core language                   |
| Streamlit    | Web app frontend                |
| Pyro         | Bayesian inference in PyTorch   |
| PyWavelets   | Wavelet transform utilities     |
| NumPy        | Numerical operations            |
| scikit-image | Image I/O, metrics (PSNR, SSIM) |
| PIL (Pillow) | Image file manipulation         |

---

## ✅ Use Cases & Services

This app provides a strong base to offer freelance AI/ML services on **Fiverr**, **Upwork**, or academic projects:

### 🔧 Real-world Applications:

* **Satellite/SAR Image Denoising**
* **Medical Imaging** (MRI/CT noise suppression)
* **Restoration of old grayscale photos**
* **Signal denoising for radar or communication data**

### 💼 Services Offered:

* Convert MATLAB-based image denoising to Python
* Build Streamlit apps for research workflows
* Design Bayesian models using Pyro
* Customize denoising pipelines for edge devices
* Package AI demos for academic publication or thesis

---

## 🚀 Try the App

You can test the live version here:

🔗 **Hugging Face Space:** [https://huggingface.co/spaces/wajihh57/smart-image-cleaner](https://huggingface.co/spaces/wajihh57/smart-image-cleaner)

---

## 🧩 How the Project Works (Step-by-Step)

### 1. **Image Loading**

* Load sample (camera), SAR benchmark, or custom uploaded image
* Image is converted to grayscale and normalized

### 2. **Noise Addition**

* Gaussian noise is added with user-selected variance

### 3. **Wavelet Decomposition**

* Discomposition via `pywt.wavedec2`
* Coefficients and slices stored for reconstruction

### 4. **1/f Prior Construction**

* Prior assumes image wavelet coefficients follow `1/f` power spectrum
* Used to shape Bayesian posterior in Pyro

### 5. **Bayesian Inference (Pyro)**

* SVI estimates posterior of wavelet coefficients
* Custom model/guide optimize mean & std

### 6. **Image Reconstruction**

* Posterior means reshaped into wavelet format
* Inverse DWT reconstructs denoised image

### 7. **Performance Metrics**

* PSNR and SSIM computed between original, noisy, and denoised

### 8. **Visualization & Download**

* Side-by-side image display
* Interactive wavelet level slider
* Noisy and denoised image downloads

---

## 🏁 How to Run Locally

```bash
# 1. Clone the repo
https://github.com/wajihh/smart-image-cleaner.git

# 2. Create and activate virtual environment
uv venv .venv
.venv\Scripts\activate  # Windows

# 3. Install dependencies
uv pip install -r requirements.txt

# 4. (Optional) Lock for reproducibility
uv pip compile requirements.txt

# 5. Launch app
streamlit run app.py
```

---

## 🧾 Requirements (`requirements.txt`)

```txt
streamlit
numpy
pywavelets
pyro-ppl
scikit-image
Pillow
matplotlib
```

---

## 📁 Project Structure

```
smart_image_cleaner/
├── app.py                    # Streamlit GUI
├── utils.py                 # Image I/O + wavelet tools
├── bayesian_denoiser.py     # Pyro inference model
├── assets/
│   └── sar_image.png        # SAR benchmark image
├── requirements.txt
└── uv.lock
```

---

## 🤝 Contributing / Forking

Feel free to fork this project, improve the model, or redesign the UI. PRs welcome!

---

## 🧑‍💻 Author

Wajih Humayun — AI/ML Engineer with background in avionics systems and wavelet-based signal/image processing

📫 Connect: [github.com/wajihh](https://github.com/wajihh/smart-image-cleaner)

---

## ⭐ Star this project if you found it useful!

Let's build more research-to-reality AI tools!
