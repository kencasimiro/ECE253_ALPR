import os
import importlib.util
import urllib.request
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from typing import Optional

from degradation import create_pillbox_psf
from stage1_restoration import select_torch_device


SWINIR_ARCH_URL = (
    "https://raw.githubusercontent.com/JingyunLiang/SwinIR/main/models/network_swinir.py"
)
SWINIR_REAL_SR_X4_URL = (
    "https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/"
    "003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth"
)


def load_pretrained_swinir_real_sr_x4(
    save_dir: str = "checkpoints",
    device: Optional[str] = None,
) -> Optional[torch.nn.Module]:
    """
    Downloads and loads the official pretrained SwinIR real_sr 4x (medium) model.
    Requires `timm` (`pip install timm`). Returns None cleanly if offline or if
    `timm` is missing so Stage2SwinIR falls back without crashing.
    """
    try:
        import timm  # noqa: F401
    except ImportError:
        print("[SwinIR] 'timm' is not installed (run: python -m pip install timm). Using OpenCV fallback.")
        return None

    os.makedirs(save_dir, exist_ok=True)
    arch_path = os.path.join(save_dir, "network_swinir.py")
    weights_path = os.path.join(save_dir, "003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth")

    try:
        if not os.path.exists(arch_path):
            print(f"[SwinIR] Downloading official architecture to {arch_path}...")
            urllib.request.urlretrieve(SWINIR_ARCH_URL, arch_path)
        if not os.path.exists(weights_path):
            print(f"[SwinIR] Downloading real_sr 4x weights (~64 MB) to {weights_path}...")
            urllib.request.urlretrieve(SWINIR_REAL_SR_X4_URL, weights_path)
            print("[SwinIR] Weights download complete.")
    except Exception as e:
        print(f"[SwinIR] Download failed ({e}); using OpenCV fallback.")
        return None

    try:
        spec = importlib.util.spec_from_file_location("network_swinir", arch_path)
        swin_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(swin_mod)

        dev = select_torch_device(device)
        model = swin_mod.SwinIR(
            upscale=4,
            in_chans=3,
            img_size=64,
            window_size=8,
            img_range=1.0,
            depths=[6, 6, 6, 6, 6, 6],
            embed_dim=180,
            num_heads=[6, 6, 6, 6, 6, 6],
            mlp_ratio=2,
            upsampler="nearest+conv",
            resi_connection="1conv",
        )

        try:
            ckpt = torch.load(weights_path, map_location=dev, weights_only=True)
        except TypeError:
            ckpt = torch.load(weights_path, map_location=dev)

        if isinstance(ckpt, dict):
            state_dict = ckpt.get("params_ema") or ckpt.get("params") or ckpt
        else:
            state_dict = ckpt

        model.load_state_dict(state_dict, strict=True)
        model.eval().to(dev)
        print(f"[SwinIR] Loaded pretrained SwinIR-M real_sr 4x on device={dev}.")
        return model
    except Exception as e:
        print(f"[SwinIR] Initialization error ({e}); using OpenCV fallback.")
        return None


class Stage2Classical:
    """
    Stage 2 Classical Pipeline and Modification 2:
    - Separable 2D Lanczos-3 polyphase upsampling (up_M)
    - 2D DFT Regularized Wiener Deconvolution in YCrCb space (Eq. 2)
    - Cross-Stage Wavelet Noise Coupling K_NSR(sigma_hat_n) (Eq. 6)
    - Directional Alphanumeric Stroke Enhancement via Sobel kernels (Eq. 7)
    """
    def __init__(
        self,
        upsample_factor: int = 2,
        defocus_radius: Optional[float] = 1.2,
        fixed_k_nsr: float = 0.035,
        kappa: float = 18.0,
        k_min: float = 0.035,
        k_max: float = 0.20,
        use_stroke_booster: bool = True,
        lambda_stroke: float = 0.06,
    ):
        self.upsample_factor = upsample_factor
        self.defocus_radius = defocus_radius
        self.fixed_k_nsr = fixed_k_nsr
        self.kappa = kappa
        self.k_min = k_min
        self.k_max = k_max
        self.use_stroke_booster = use_stroke_booster
        self.lambda_stroke = lambda_stroke

    def compute_coupled_k_nsr(self, sigma_hat_n: Optional[float]) -> float:
        """Eq. (6): K_NSR(sigma_hat_n) = clip(kappa * (sigma_hat_n / 255)^2, K_min, K_max)"""
        if sigma_hat_n is None:
            return self.fixed_k_nsr
        k_val = self.kappa * ((sigma_hat_n / 255.0) ** 2)
        return float(np.clip(k_val, self.k_min, self.k_max))

    @staticmethod
    def estimate_defocus_radius_cepstrum(y_chan: np.ndarray, r_min: float = 1.0, r_max: float = 4.5) -> float:
        """Blind defocus radius R estimation via cepstral zero-crossing search."""
        f_mag = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(y_chan.astype(np.float32)))))
        cepstrum = np.abs(np.fft.fftshift(np.fft.ifft2(f_mag)))
        cy, cx = cepstrum.shape[0] // 2, cepstrum.shape[1] // 2

        best_r = 1.5
        min_energy = float("inf")
        for r_cand in np.linspace(r_min, r_max, 10):
            rr = int(round(r_cand * 2.0))
            if 2 <= rr < min(cy, cx):
                ring_val = float(cepstrum[cy, cx + rr] + cepstrum[cy + rr, cx])
                if ring_val < min_energy:
                    min_energy = ring_val
                    best_r = float(r_cand)
        return best_r

    @staticmethod
    def wiener_deconvolve_2d(y_norm: np.ndarray, radius: float, k_nsr: float, pad: int = 24) -> np.ndarray:
        """Eq. (2): 2D DFT Regularized Wiener Filter with reflect-padding."""
        if radius <= 0.55:
            return y_norm.astype(np.float32)

        y_pad = cv2.copyMakeBorder(y_norm, pad, pad, pad, pad, borderType=cv2.BORDER_REFLECT)
        Hp, Wp = y_pad.shape

        psf_small = create_pillbox_psf(radius)
        kh, kw = psf_small.shape
        psf_full = np.zeros((Hp, Wp), dtype=np.float32)
        y_start = (Hp - kh) // 2
        x_start = (Wp - kw) // 2
        psf_full[y_start:y_start + kh, x_start:x_start + kw] = psf_small
        psf_shifted = np.fft.ifftshift(psf_full)

        G_uv = np.fft.fft2(y_pad)
        H_uv = np.fft.fft2(psf_shifted)
        H_conj = np.conj(H_uv)
        H_mag_sq = np.abs(H_uv) ** 2

        wiener_transfer = H_conj / (H_mag_sq + k_nsr)
        f_hat_pad = np.real(np.fft.ifft2(wiener_transfer * G_uv))

        f_hat = f_hat_pad[pad:pad + y_norm.shape[0], pad:pad + y_norm.shape[1]]
        return np.clip(f_hat, 0.0, 1.0).astype(np.float32)

    @staticmethod
    def sobel_stroke_enhancement(y_deconv: np.ndarray, lambda_s: float) -> np.ndarray:
        """Eq. (7): Directional Alphanumeric Stroke Enhancement."""
        gx = cv2.Sobel(y_deconv, cv2.CV_32F, 1, 0, ksize=3) / 8.0
        gy = cv2.Sobel(y_deconv, cv2.CV_32F, 0, 1, ksize=3) / 8.0
        grad_mag = np.sqrt(gx ** 2 + gy ** 2)
        return np.clip(y_deconv + lambda_s * grad_mag, 0.0, 1.0)

    def process(self, img_rgb_uint8: np.ndarray, sigma_hat_n: Optional[float] = None) -> np.ndarray:
        H, W, _ = img_rgb_uint8.shape

        if self.upsample_factor > 1:
            img_up = cv2.resize(
                img_rgb_uint8,
                (W * self.upsample_factor, H * self.upsample_factor),
                interpolation=cv2.INTER_LANCZOS4,
            )
        else:
            img_up = img_rgb_uint8.copy()

        ycrcb = cv2.cvtColor(img_up, cv2.COLOR_RGB2YCrCb)
        Y_chan, Cr_chan, Cb_chan = cv2.split(ycrcb)
        y_norm = Y_chan.astype(np.float32) / 255.0

        radius = (
            self.defocus_radius
            if self.defocus_radius is not None
            else self.estimate_defocus_radius_cepstrum(Y_chan)
        )
        k_nsr = self.compute_coupled_k_nsr(sigma_hat_n)

        y_deconv = self.wiener_deconvolve_2d(y_norm, radius=radius, k_nsr=k_nsr)

        if self.use_stroke_booster and self.lambda_stroke > 0:
            y_final = self.sobel_stroke_enhancement(y_deconv, self.lambda_stroke)
        else:
            y_final = y_deconv

        Y_out = (y_final * 255.0).round().astype(np.uint8)
        return cv2.cvtColor(cv2.merge([Y_out, Cr_chan, Cb_chan]), cv2.COLOR_YCrCb2RGB)


class Stage2SwinIR:
    """
    Stage 2 AI Pipeline (`S2-AI-Ours`):
    Runs memory-safe tiled SwinIR 4x restoration (window_size=8 aligned)
    followed by gentle High-Boost Glyph Stroke Sharpening.
    """
    def __init__(
        self,
        scale: int = 4,
        swinir_model: Optional[torch.nn.Module] = None,
        tile_size: int = 128,
        tile_overlap: int = 16,
        window_size: int = 8,
        high_boost_gain: float = 0.25,
    ):
        self.scale = scale
        self.swinir_model = swinir_model
        self.tile_size = tile_size
        self.tile_overlap = tile_overlap
        self.window_size = window_size
        self.high_boost_gain = high_boost_gain

    def high_boost_glyph_filter(self, img_rgb_uint8: np.ndarray) -> np.ndarray:
        ycrcb = cv2.cvtColor(img_rgb_uint8, cv2.COLOR_RGB2YCrCb)
        Y, Cr, Cb = cv2.split(ycrcb)
        y_f = Y.astype(np.float32) / 255.0

        lowpass = cv2.GaussianBlur(y_f, (0, 0), sigmaX=1.0)
        y_hb = np.clip(y_f + self.high_boost_gain * (y_f - lowpass), 0.0, 1.0)
        y_sharp = Stage2Classical.sobel_stroke_enhancement(y_hb, lambda_s=0.06)

        Y_out = (y_sharp * 255.0).round().astype(np.uint8)
        return cv2.cvtColor(cv2.merge([Y_out, Cr, Cb]), cv2.COLOR_YCrCb2RGB)

    def process(self, img_rgb_uint8: np.ndarray, target_scale: int = 2) -> np.ndarray:
        H, W, _ = img_rgb_uint8.shape
        if self.swinir_model is not None:
            sr_rgb = self._run_tiled_swinir(img_rgb_uint8)
        else:
            up_4x = cv2.resize(
                img_rgb_uint8, (W * self.scale, H * self.scale), interpolation=cv2.INTER_LANCZOS4
            )
            sr_rgb = cv2.detailEnhance(up_4x, sigma_s=8, sigma_r=0.10)

        if target_scale != self.scale:
            sr_rgb = cv2.resize(sr_rgb, (W * target_scale, H * target_scale), interpolation=cv2.INTER_AREA)

        return self.high_boost_glyph_filter(sr_rgb)

    def _run_tiled_swinir(self, img_rgb_uint8: np.ndarray) -> np.ndarray:
        device = next(self.swinir_model.parameters()).device
        H, W, _ = img_rgb_uint8.shape
        s = self.scale
        ws = self.window_size

        x_full = (
            torch.from_numpy(img_rgb_uint8.astype(np.float32) / 255.0)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(device)
        )

        stride = max(ws * 2, self.tile_size - self.tile_overlap)
        ys = list(range(0, max(1, H - self.tile_size + 1), stride))
        if ys[-1] + self.tile_size < H:
            ys.append(max(0, H - self.tile_size))
        xs = list(range(0, max(1, W - self.tile_size + 1), stride))
        if xs[-1] + self.tile_size < W:
            xs.append(max(0, W - self.tile_size))

        out_acc = torch.zeros((1, 3, H * s, W * s), dtype=torch.float32, device=device)
        w_acc = torch.zeros((1, 1, H * s, W * s), dtype=torch.float32, device=device)

        with torch.no_grad():
            for y0 in ys:
                y1 = min(H, y0 + self.tile_size)
                for x0 in xs:
                    x1 = min(W, x0 + self.tile_size)
                    tile = x_full[:, :, y0:y1, x0:x1]
                    th, tw = tile.shape[2], tile.shape[3]

                    # Pad each tile to a multiple of window_size (8)
                    pad_b = (ws - th % ws) % ws
                    pad_r = (ws - tw % ws) % ws
                    if pad_b > 0 or pad_r > 0:
                        tile_in = F.pad(tile, (0, pad_r, 0, pad_b), mode="replicate")
                    else:
                        tile_in = tile

                    tile_out = self.swinir_model(tile_in)
                    tile_out = tile_out[:, :, : th * s, : tw * s]

                    out_acc[:, :, y0 * s : y1 * s, x0 * s : x1 * s] += tile_out
                    w_acc[:, :, y0 * s : y1 * s, x0 * s : x1 * s] += 1.0

        merged = (out_acc / w_acc.clamp(min=1e-6)).clamp(0.0, 1.0)
        return (merged.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)