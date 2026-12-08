# Nighttime License Plate & Roadway Text Recognition Under High-ISO Noise and Long-Range Defocus Blur

**ECE 253 — Fundamentals of Digital Image Processing (UC San Diego)**  
**Author:** Kenneth Casimiro (`kcasimiro@ucsd.edu`)

This repository implements and benchmarks a dual-stage image restoration framework for **Nighttime Automatic License Plate Recognition (ALPR)**. It systematically compares **classical Digital Image Processing (DIP)** pipelines against **deep restoration networks (Zero-DCE & SwinIR 4×)** across single-artifact and cascaded degradation regimes, evaluated end-to-end with **YOLOv8n** plate detection and **EasyOCR** text recognition.

---

## System Overview & Evaluated Pipelines

We model nighttime degradation as a four-step physical camera cascade:

$$y(x) = \mathcal{C}\!\left(\left[\left(x^\gamma * h_R\right)\downarrow_M\right] + \eta_{\text{shot}}(\tilde{x}) + \eta_{\text{read}}\right)$$

where $\gamma > 1$ is low-light gamma compression, $h_R$ is a circular disk defocus PSF of radius $R$, $\downarrow_M$ is spatial decimation, $\eta_{\text{shot}}$ is Poisson photon shot noise, $\eta_{\text{read}}$ is Gaussian readout noise, and $\mathcal{C}(\cdot)$ is 8-bit ADC clipping.

We evaluate **10 pipelines** across Stage 1 (Noise & Glare), Stage 2 (Decimation & Blur), and combined cascades:

| Pipeline ID | Category | Description |
| :--- | :--- | :--- |
| `Baseline-Raw` | Baseline | Unprocessed degraded input |
| `S1-Conv` | Stage 1 (Classical) | CIELAB $L^*a^*b^*$ decoupling + 2D-DWT (`db4`) BayesShrink (MAD $\sigma_n$) + CLAHE |
| `S1-AI-Base` | Stage 1 (AI) | Unmodified Zero-DCE (8-iteration curve enhancement) |
| `S1-AI-Ours` | Stage 1 (AI + Mod 1) | Zero-DCE + Spatial Retroreflective Glare Mask ($\tau = 0.80$) + Scene Luminance Gate ($0.42$) + Bilateral filter |
| `S2-Conv` | Stage 2 (Classical) | Lanczos upsampling ($\uparrow_M$) + 2D DFT Wiener deconvolution (fixed $K_{\text{NSR}}$) |
| `S2-Conv-Ours` | Stage 2 (Classical + Mod 2) | Lanczos + Wavelet-Noise-Coupled Wiener $K_{\text{NSR}}(\sigma_n)$ + Directional Sobel Stroke Booster ($\lambda_s = 0.06$) |
| `S2-AI-Ours` | Stage 2 (AI) | Pretrained SwinIR ($4\times$) tiled blind super-resolution + high-boost glyph sharpening |
| `Cascade-A` | Combined (Order A) | `S1-Conv` $\rightarrow$ `S2-Conv-Ours` (Denoise first, then deconvolve) |
| `Cascade-B` | Combined (Order B) | `S2-Conv` $\rightarrow$ `S1-Conv` (Deconvolve first, then denoise) |
| `Hybrid-AI` | Combined (AI) | `S1-AI-Ours` $\rightarrow$ `S2-AI-Ours` (Glare-masked Zero-DCE $\rightarrow$ SwinIR $4\times$) |

---

## Repository Structure

```text
ece253_night_alpr/
├── run_all.py               # Master script: runs Synthetic, CCPD, and UCSD benchmarks + LaTeX tables
├── degradation.py           # Physical forward degradation model (Eq. 3)
├── stage1_*.py              # Classical (DWT/CLAHE) & AI (Zero-DCE + Glare Mask) Stage 1 modules
├── stage2_*.py              # Classical (Wiener/Sobel) & AI (SwinIR 4x) Stage 2 modules
├── data_ucsd/               # Included: 50 UCSD Nighttime Field captures (Gilman, Hopkins, Pangea)
├── dataset_ccpd/            # External (not tracked in Git): CCPD2019 subsets
├── weights/                 # Pretrained model checkpoints (YOLOv8n, Zero-DCE, SwinIR)
├── results_final/           # Output tables (.tex/.csv) and 2x5 visual comparison strips
└── README.md
```

---

## Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/<your-username>/ece253_night_alpr.git
   cd ece253_night_alpr
   ```

2. **Create a virtual environment and install dependencies:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install torch torchvision numpy opencv-python PyWavelets scikit-image ultralytics easyocr timm pandas matplotlib
   ```
   *(Supports CUDA GPUs, Apple Silicon MPS via `--use_gpu`, or CPU fallback.)*

3. **Pretrained Weights:**
   Place or download the following weights into your configured weights directory:
   - **YOLOv8n License Plate Detector:** Pretrained license-plate detection weights (`.pt`).
   - **Zero-DCE:** Official `Epoch99.pth` weights from [Li-Chongyi/Zero-DCE](https://github.com/Li-Chongyi/Zero-DCE).
   - **SwinIR 4× (`real_sr`):** Official `003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth` from [JingyunLiang/SwinIR](https://github.com/JingyunLiang/SwinIR).

---

## Datasets

### 1. UCSD Nighttime Field Dataset (`data_ucsd/` — Included)
This dataset is **already included** in the `data_ucsd/` folder. It contains **50 real nighttime US license plate captures** collected across UC San Diego parking structures (**Gilman, Hopkins, and Pangea**) under sodium-vapor, LED, and headlight illumination, along with ground-truth bounding boxes and alphanumeric transcripts.

### 2. Controlled Synthetic Benchmark (Auto-Generated)
Generated automatically at runtime via `degradation.py` using clean daytime reference plates swept across:
- Readout noise: $\sigma_{\text{read}} \in \{15, 30, 50\}$
- Defocus blur radius: $R \in \{2, 4, 6\}$
- Decimation factor: $M = 2$

With `--synth_plates 22`, this produces **198 paired images** for exact full-reference PSNR and SSIM evaluation.

### 3. CCPD2019 (`dataset_ccpd/` — External Download Required)
Because CCPD2019 is ~12 GB, it is excluded from Git. To run the CCPD benchmarks:
1. Download **CCPD2019** from the official repository: [detectRecog/CCPD](https://github.com/detectRecog/CCPD).
2. Extract it so the folder structure looks like:
   ```text
   dataset_ccpd/
   ├── ccpd_db/     # Filtered automatically to dark frames (brightness <= 55) for CCPD-Night
   ├── ccpd_blur/   # Used for CCPD-Blur
   └── ccpd_fn/     # Used for CCPD-Distance
   ```

---

## Usage

### Quick Smoke Test (Fast Verification)
Runs 9 synthetic images, 5 images per CCPD subset, and the 50-image UCSD dataset into a separate `results_check/` directory:
```bash
python run_all.py \
    --ccpd_root /path/to/dataset_ccpd \
    --ucsd_dir data_ucsd \
    --synth_plates 1 \
    --ccpd_max_samples 5 \
    --decimation 2 \
    --ocr_engine easyocr \
    --save_visuals 2 \
    --out_dir results_check \
    --use_gpu
```
*(Tip: Add `--no_swinir` to verify paths and metrics in under a minute without running SwinIR 4×.)*

### Full Benchmark Sweep (Paper / Presentation Results)
Runs the full 198-image Synthetic sweep, 500-image CCPD evaluation, and 50-image UCSD field benchmark, exporting LaTeX tables and $2 \times 5$ visual comparison strips to `results_final/`:
```bash
python run_all.py \
    --ccpd_root /path/to/dataset_ccpd \
    --ucsd_dir data_ucsd \
    --synth_plates 22 \
    --ccpd_max_samples 500 \
    --decimation 2 \
    --ocr_engine easyocr \
    --save_visuals 5 \
    --out_dir results_final \
    --use_gpu
```

---

## Key Results Summary

### Macro-Averaged System Performance (All 5 Datasets)
| Pipeline ID | Macro mAP@50 (%) $\uparrow$ | Macro AP@70 (%) $\uparrow$ | Macro CER $\downarrow$ | Key Takeaway |
| :--- | :---: | :---: | :---: | :--- |
| `Baseline-Raw` | 39.1% | 34.0% | 0.627 | Raw nighttime baseline |
| `S1-Conv` | 43.8% | 38.6% | 0.567 | Best lightweight CPU-only OCR (#1 CER on CCPD-Night: `0.446`) |
| `S1-AI-Ours` | 39.8% | 36.3% | 0.580 | Glare mask + luminance gate beats unmodified Zero-DCE by `+10.4%` mAP@50 |
| `Cascade-A` | 26.3% | 21.2% | 0.599 | Beats reversed `Cascade-B` (`22.2%` mAP, `0.662` CER) on every dataset |
| `Hybrid-AI` | 65.4% | **54.6%** | 0.604 | Best strict AP@70 & UCSD Nighttime mAP@50 (`68.4%`, ~3× baseline) |
| **`S2-AI-Ours`** | **67.2%** | 53.5% | **0.549** | **Best overall single pipeline** (SwinIR 4× + high-boost) |
