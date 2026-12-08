# Nighttime License Plate & Roadway Text Recognition Under High-ISO Noise and Long-Range Defocus Blur

**ECE 253 — Fundamentals of Digital Image Processing (UC San Diego)**

**Author:** Kenneth Casimiro (`kcasimiro@ucsd.edu`)

This repository implements and benchmarks a dual-stage image restoration framework for **Nighttime Automatic License Plate Recognition (ALPR)**. It systematically compares **classical Digital Image Processing (DIP)** pipelines against **deep restoration networks (Zero-DCE & SwinIR $4\times$)** across single-artifact and cascaded degradation regimes, evaluated end-to-end with **YOLOv8n** plate detection and **EasyOCR** text recognition across **1,748 total images**.

## System Overview & Evaluated Pipelines

We model nighttime degradation as a four-step physical camera cascade:

$$
y(x) = \mathcal{C}\!\left(\left[\left(x^\gamma * h_R\right)\downarrow_M\right] + \eta_{\text{shot}}(\tilde{x}) + \eta_{\text{read}}\right)
$$

where $\gamma > 1$ is low-light gamma compression, $h_R$ is a circular disk defocus PSF of radius $R$, $\downarrow_M$ is spatial decimation, $\eta_{\text{shot}}$ is Poisson photon shot noise, $\eta_{\text{read}}$ is Gaussian readout noise, and $\mathcal{C}(\cdot)$ is 8-bit ADC clipping.

We evaluate **10 pipelines** across Stage 1 (Noise & Glare), Stage 2 (Decimation & Blur), and combined cascades:

| Pipeline ID | Category | Description |
| ----- | ----- | ----- |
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

## Repository Structure

```text
ece253_night_alpr/
├── run_all.py               # Master script: runs Synthetic, CCPD, and UCSD benchmarks + LaTeX tables
├── degradation.py           # Physical forward degradation model (Eq. 3)
├── stage1_*.py              # Classical (DWT/CLAHE) & AI (Zero-DCE + Glare Mask) Stage 1 modules
├── stage2_*.py              # Classical (Wiener/Sobel) & AI (SwinIR 4x) Stage 2 modules
├── requirements.txt         # Python dependencies
├── data_ucsd/               # Included: 50 UCSD Nighttime Field captures (Gilman, Hopkins, Pangea)
├── dataset_ccpd/            # External (not tracked in Git): CCPD2019 subsets
├── weights/                 # Pretrained model checkpoints (YOLOv8n, Zero-DCE, SwinIR)
├── results_final/           # Saved benchmark tables (.tex/.csv), figures, and 2x5 visual strips
└── README.md
```

## Installation

1. **Clone the repository:**

   ```bash
   git clone https://github.com/kencasimiro/ece253_night_alpr.git
   cd ece253_night_alpr
   ```

2. **Create a virtual environment and install dependencies:**

   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

   **Required Libraries (`requirements.txt`):**
   - **Deep Learning & Models:** `torch`, `torchvision`, `timm` (SwinIR architecture), `ultralytics` (YOLOv8n plate detection), and `easyocr` (text recognition).
   - **Classical DIP & Metrics:** `opencv-python`, `PyWavelets` (2D-DWT `db4` BayesShrink), `scikit-image` (PSNR/SSIM), `scipy`, and `numpy`.
   - **Exports & Visuals:** `pandas` (LaTeX/summary tables), `matplotlib` ($2 \times 5$ visual comparison strips), `Pillow`, and `tqdm`.

   *(Supports CUDA GPUs, Apple Silicon MPS via `--use_gpu`, or CPU fallback.)*

3. **Pretrained Weights:**
   Place or download the following weights into your configured `weights/` directory:
   - **YOLOv8n License Plate Detector:** Pretrained license-plate detection weights (`.pt`).
   - **Zero-DCE:** Official `Epoch99.pth` weights from [Li-Chongyi/Zero-DCE](https://github.com/Li-Chongyi/Zero-DCE).
   - **SwinIR $4\times$ (`real_sr`):** Official `003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth` from [JingyunLiang/SwinIR](https://github.com/JingyunLiang/SwinIR).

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

Because CCPD2019 is $\sim 12\text{ GB}$, it is excluded from Git. To run the CCPD benchmarks:

1. Download **CCPD2019** from the official repository: [detectRecog/CCPD](https://github.com/detectRecog/CCPD).
2. Extract it so the folder structure looks like:

   ```text
   dataset_ccpd/
   ├── ccpd_db/     # Filtered automatically to dark frames (brightness <= 55) for CCPD-Night (N=500)
   ├── ccpd_blur/   # Used for CCPD-Blur (N=500)
   └── ccpd_fn/     # Used for CCPD-Distance (N=500)
   ```

#### Direct Download via Zenodo Mirror (Recommended — `curl` or `wget`)
```bash
mkdir -p dataset_ccpd

# Using curl (works out-of-the-box on macOS & Linux):
curl -L "https://zenodo.org/records/15647076/files/CCPD2019.tar.xz?download=1" -o CCPD2019.tar.xz

# Or using wget:
# wget -O CCPD2019.tar.xz "https://zenodo.org/records/15647076/files/CCPD2019.tar.xz?download=1"

# Extract into dataset_ccpd/ and remove the archive to save disk space:
tar -xf CCPD2019.tar.xz -C dataset_ccpd --strip-components=1
rm CCPD2019.tar.xz
```

#### Verify CCPD Extraction
Run this quick check to confirm the three required subdirectories are populated:
```bash
ls -d dataset_ccpd/ccpd_db dataset_ccpd/ccpd_blur dataset_ccpd/ccpd_fn
```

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

*(Tip: Add `--no_swinir` to verify paths and metrics in under a minute without running SwinIR $4\times$.)*

### Full Benchmark Sweep (Final Results — 1,748 Images)

Runs the full 198-image Synthetic sweep, 500-image CCPD-Night, 500-image CCPD-Blur, 500-image CCPD-Distance, and 50-image UCSD field benchmark, exporting LaTeX tables and $2 \times 5$ visual comparison strips to `results_final/`:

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

## Results Folder (`results_final/`)

All quantitative outputs, paper-ready LaTeX tables, and qualitative visual diagnostics from the 1,748-image benchmark are saved in `results_final/` (smoke-test runs write the same structure to `results_check/`):

```text
results_final/
├── synthetic_table.tex          # LaTeX table: Controlled Synthetic Benchmark (N=198)
├── ccpd_night_table.tex         # LaTeX table: CCPD-Night dark-filtered split (N=500)
├── ccpd_blur_table.tex          # LaTeX table: CCPD-Blur motion/defocus split (N=500)
├── ccpd_distance_table.tex      # LaTeX table: CCPD-Distance small-plate split (N=500)
├── ucsd_table.tex               # LaTeX table: UCSD Nighttime Field Dataset (N=50)
├── all_datasets_table.tex       # Combined LaTeX table & macro-averaged summary across all 5 splits
├── *.csv                        # Raw per-dataset and macro-averaged metric spreadsheets
├── proposal_figure.png          # 5-panel artifact progression strip (Clean → Noise → Blur/LR → Combined → Restored)
└── visuals/                     # 2x5 side-by-side rectified plate restoration strips with EasyOCR predictions & CER
    ├── synthetic/               # Sample visual strips from the Controlled Synthetic sweep
    ├── ccpd_night/              # Sample visual strips from CCPD-Night
    ├── ccpd_blur/               # Sample visual strips from CCPD-Blur
    ├── ccpd_distance/           # Sample visual strips from CCPD-Distance
    └── ucsd/                    # Sample visual strips from the UCSD Nighttime Field Dataset
```

## Final Benchmark Results (1,748 Images)

### Macro-Averaged Summary (All 5 Datasets)

| Pipeline ID | PSNR (dB) | SSIM | NIQE $\downarrow$ | mAP@50 (%) $\uparrow$ | AP@70 (%) $\uparrow$ | CER $\downarrow$ | Exact Acc (%) $\uparrow$ |
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- |
| `Baseline-Raw` | 33.28 | 0.770 | 5.754 | 38.94% | 32.03% | 0.618 | 4.32% |
| `S1-Conv` | 20.55 | 0.703 | 5.880 | 36.42% | 29.78% | 0.593 | 4.44% |
| `S1-AI-Base` | 12.77 | 0.566 | 5.769 | 31.59% | 26.66% | 0.643 | 4.08% |
| `S1-AI-Ours` | 17.40 | 0.609 | 5.773 | 35.01% | 29.88% | 0.619 | 4.84% |
| `S2-Conv` | 26.43 | 0.700 | 5.734 | 34.35% | 29.40% | 0.617 | **5.16%** |
| `S2-Conv-Ours` | 26.47 | 0.700 | 5.735 | 34.27% | 28.97% | 0.612 | 4.88% |
| **`S2-AI-Ours`** | 25.29 | 0.753 | 5.876 | **56.55%** | **44.82%** | **0.579** | 4.84% |
| `Cascade-A` | 20.19 | 0.619 | 5.857 | 31.11% | 25.12% | 0.601 | 4.96% |
| `Cascade-B` | 17.89 | 0.499 | 5.714 | 24.28% | 20.44% | 0.654 | 4.04% |
| `Hybrid-AI` | 16.57 | 0.630 | 5.863 | 52.63% | 44.19% | 0.600 | 4.52% |

### Per-Dataset Key Findings

- **CCPD-Night ($N = 500$):** `S2-AI-Ours` (SwinIR $4\times$) leads localization (`66.20%` mAP@50, `51.83%` AP@70) and Exact Accuracy (`8.20%`), while classical `S1-Conv` achieves the lowest CER (`0.446` vs. `0.491` raw).
- **CCPD-Blur ($N = 500$):** `S2-AI-Ours` boosts mAP@50 by `+19.8` points (`79.51%` vs. `59.73%` raw) and AP@70 to `73.74%`. Classical `S1-Conv` achieves the lowest blur CER (`0.655`), and `S2-Conv` reaches `2.00%` Exact Accuracy.
- **CCPD-Distance ($N = 500$):** `S2-AI-Ours` leads detection (`74.42%` mAP@50, `56.46%` AP@70), while classical `S2-Conv` achieves the lowest CER (`0.423`) and highest Exact Accuracy (`11.00%`).
- **Controlled Synthetic ($N = 198$):** `Hybrid-AI` achieves the highest SSIM (`0.532`, $3.9\times$ baseline) and lowest CER (`0.610`), while `S2-AI-Ours` leads PSNR (`12.84 dB`). `Cascade-A` decisively outperforms reversed `Cascade-B` (`+2.76 dB` PSNR, $4\times$ SSIM, `-0.171` CER), validating our noise-coloring hypothesis.
- **UCSD Nighttime Field ($N = 50$):** `Hybrid-AI` nearly triples YOLOv8n detection (`68.40%` mAP@50 vs. `23.08%` raw) and quadruples strict AP@70 (`52.21%` vs. `12.00%`), while `S2-AI-Ours` achieves the lowest CER (`0.680`).
- **Modification 1 (`S1-AI-Ours` vs. `S1-AI-Base`):** Adding the retroreflective glare mask and scene luminance gate improves macro mAP@50 (`+3.43%`), AP@70 (`+3.22%`), Exact Accuracy (`+0.76%`), and CER (`-0.024`) over unmodified Zero-DCE.
