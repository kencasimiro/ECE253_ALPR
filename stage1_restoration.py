import cv2
import numpy as np
import pywt
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


def select_torch_device(preferred: Optional[str] = None) -> str:
    """Selects CUDA, Apple Silicon MPS, or CPU automatically."""
    if preferred is not None:
        return preferred
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Stage1Classical:
    """
    Stage 1 Classical Pipeline:
    - CIE L*a*b* luminance/chrominance decoupling
    - J-level 2D-DWT (Daubechies db4) on L*
    - Donoho MAD noise estimation on HH_1 (Eq. 1)
    - Adaptive BayesShrink soft thresholding
    - Median filtering on chroma (a*, b*)
    - CLAHE + optional Unsharp Masking on reconstructed L*
    """
    def __init__(
        self,
        wavelet: str = "db4",
        level: int = 2,
        clahe_clip: float = 2.2,
        clahe_grid: Tuple[int, int] = (8, 8),
        unsharp_amount: float = 0.5,
    ):
        self.wavelet = wavelet
        self.level = level
        self.clahe_clip = clahe_clip
        self.clahe_grid = clahe_grid
        self.unsharp_amount = unsharp_amount

    @staticmethod
    def estimate_mad_noise(hh1_subband: np.ndarray) -> float:
        """Eq. (1): sigma_hat_n = Median(|HH_1|) / 0.6745"""
        return float(np.median(np.abs(hh1_subband)) / 0.6745)

    @staticmethod
    def bayesshrink_subband(subband: np.ndarray, sigma_n: float) -> np.ndarray:
        """Adaptive BayesShrink soft thresholding."""
        sigma_y_sq = float(np.mean(subband ** 2))
        sigma_n_sq = sigma_n ** 2
        sigma_x = np.sqrt(max(sigma_y_sq - sigma_n_sq, 0.0))

        if sigma_x < 1e-6:
            return np.zeros_like(subband)

        threshold = sigma_n_sq / sigma_x
        return pywt.threshold(subband, value=threshold, mode="soft")

    def process(self, img_rgb_uint8: np.ndarray, apply_unsharp: bool = True) -> Tuple[np.ndarray, float]:
        lab = cv2.cvtColor(img_rgb_uint8, cv2.COLOR_RGB2LAB)
        L_chan, a_chan, b_chan = cv2.split(lab)
        L_float = L_chan.astype(np.float32)

        max_valid_level = pywt.dwt_max_level(min(L_float.shape), pywt.Wavelet(self.wavelet).dec_len)
        dec_level = max(1, min(self.level, max_valid_level))
        coeffs = pywt.wavedec2(L_float, wavelet=self.wavelet, level=dec_level, mode="symmetric")

        _, _, hh1 = coeffs[-1]
        sigma_hat_n = self.estimate_mad_noise(hh1)

        denoised_coeffs = [coeffs[0]]
        for j in range(1, len(coeffs)):
            lh, hl, hh = coeffs[j]
            denoised_coeffs.append((
                self.bayesshrink_subband(lh, sigma_hat_n),
                self.bayesshrink_subband(hl, sigma_hat_n),
                self.bayesshrink_subband(hh, sigma_hat_n),
            ))

        L_rec = pywt.waverec2(denoised_coeffs, wavelet=self.wavelet, mode="symmetric")
        L_rec = L_rec[:L_float.shape[0], :L_float.shape[1]]
        L_rec_uint8 = np.clip(L_rec, 0, 255).round().astype(np.uint8)

        a_denoised = cv2.medianBlur(a_chan, 3)
        b_denoised = cv2.medianBlur(b_chan, 3)

        clahe = cv2.createCLAHE(clipLimit=self.clahe_clip, tileGridSize=self.clahe_grid)
        L_clahe = clahe.apply(L_rec_uint8).astype(np.float32)

        if apply_unsharp and self.unsharp_amount > 0:
            gaussian_blur = cv2.GaussianBlur(L_clahe, (0, 0), sigmaX=1.2)
            L_out = np.clip(
                L_clahe + self.unsharp_amount * (L_clahe - gaussian_blur), 0, 255
            ).astype(np.uint8)
        else:
            L_out = L_clahe.astype(np.uint8)

        lab_out = cv2.merge([L_out, a_denoised, b_denoised])
        rgb_out = cv2.cvtColor(lab_out, cv2.COLOR_LAB2RGB)
        return rgb_out, sigma_hat_n


class DCENet(nn.Module):
    """
    Zero-DCE 7-layer symmetrical CNN matching official Epoch99.pth weights.
    """
    def __init__(self, num_iters: int = 8):
        super().__init__()
        self.num_iters = num_iters
        number_f = 32
        self.e_conv1 = nn.Conv2d(3, number_f, 3, 1, 1, bias=True)
        self.e_conv2 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)
        self.e_conv3 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)
        self.e_conv4 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)
        self.e_conv5 = nn.Conv2d(number_f * 2, number_f, 3, 1, 1, bias=True)
        self.e_conv6 = nn.Conv2d(number_f * 2, number_f, 3, 1, 1, bias=True)
        self.e_conv7 = nn.Conv2d(number_f * 2, 3 * num_iters, 3, 1, 1, bias=True)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, -0.25)

    def forward(
        self,
        x: torch.Tensor,
        use_glare_mask: bool = False,
        tau_glare: float = 0.80,
        beta: float = 15.0,
        luminance_gate: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        x1 = F.relu(self.e_conv1(x))
        x2 = F.relu(self.e_conv2(x1))
        x3 = F.relu(self.e_conv3(x2))
        x4 = F.relu(self.e_conv4(x3))
        x5 = F.relu(self.e_conv5(torch.cat([x3, x4], dim=1)))
        x6 = F.relu(self.e_conv6(torch.cat([x2, x5], dim=1)))
        curve_params = torch.tanh(self.e_conv7(torch.cat([x1, x6], dim=1)))

        r_splits = torch.split(curve_params, 3, dim=1)
        i_curr = x
        for r_n in r_splits:
            i_curr = i_curr + r_n * (torch.pow(i_curr, 2) - i_curr)

        i_8 = torch.clamp(i_curr, 0.0, 1.0)

        if not use_glare_mask:
            return i_8, curve_params, None

        # Modification 1: Spatial Retroreflective Glare Mask (Eqs. 4 & 5)
        y_in = 0.299 * x[:, 0:1, :, :] + 0.587 * x[:, 1:2, :, :] + 0.114 * x[:, 2:3, :, :]
        w_glare = torch.sigmoid(-beta * (y_in - tau_glare))

        # Scene-level luminance gate: attenuates curve gain on already-bright frames
        if luminance_gate is not None:
            scene_luma = y_in.mean(dim=(2, 3), keepdim=True)
            w_scene = torch.sigmoid(-12.0 * (scene_luma - luminance_gate))
            w_eff = w_glare * w_scene
        else:
            w_eff = w_glare

        i_tilde = w_eff * i_8 + (1.0 - w_eff) * x
        return torch.clamp(i_tilde, 0.0, 1.0), curve_params, w_eff


class Stage1ZeroDCE:
    """
    Wrapper for Zero-DCE inference & fallback self-supervised curve adaptation.
    `S1-AI-Base`: unmodified Zero-DCE (`use_glare_mask=False`, `luminance_gate=None`).
    `S1-AI-Ours`: Glare Mask + Scene Luminance Gate + gentle bilateral denoising.
    """
    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        use_glare_mask: bool = True,
        tau_glare: float = 0.80,
        beta: float = 15.0,
        luminance_gate: Optional[float] = 0.42,
        apply_bilateral: bool = True,
        bilateral_d: int = 3,
        bilateral_sigma: float = 15.0,
        device: Optional[str] = None,
    ):
        self.device = select_torch_device(device)
        self.model = DCENet(num_iters=8).to(self.device)
        self.use_glare_mask = use_glare_mask
        self.tau_glare = tau_glare
        self.beta = beta
        self.luminance_gate = luminance_gate if use_glare_mask else None
        self.apply_bilateral = apply_bilateral
        self.bilateral_d = bilateral_d
        self.bilateral_sigma = bilateral_sigma

        if checkpoint_path is not None:
            try:
                state_dict = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
            except TypeError:
                state_dict = torch.load(checkpoint_path, map_location=self.device)
            self.model.load_state_dict(state_dict)
        self.model.eval()

    def adapt_single_image_zero_reference(self, x_tensor: torch.Tensor, steps: int = 12, E_target: float = 0.58):
        self.model.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        for _ in range(steps):
            optimizer.zero_grad()
            enhanced, params, _ = self.model(
                x_tensor,
                use_glare_mask=self.use_glare_mask,
                tau_glare=self.tau_glare,
                beta=self.beta,
                luminance_gate=self.luminance_gate,
            )
            mean_val = F.avg_pool2d(enhanced.mean(dim=1, keepdim=True), kernel_size=16)
            loss_exp = torch.mean(torch.pow(mean_val - E_target, 2))

            mean_rgb = torch.mean(enhanced, dim=(2, 3), keepdim=True)
            mr, mg, mb = mean_rgb[:, 0], mean_rgb[:, 1], mean_rgb[:, 2]
            loss_col = torch.mean((mr - mg) ** 2 + (mr - mb) ** 2 + (mg - mb) ** 2)

            tv_h = torch.mean(torch.abs(params[:, :, 1:, :] - params[:, :, :-1, :]))
            tv_w = torch.mean(torch.abs(params[:, :, :, 1:] - params[:, :, :, :-1]))
            loss_tv = tv_h + tv_w

            loss = 10.0 * loss_exp + 5.0 * loss_col + 200.0 * loss_tv
            loss.backward()
            optimizer.step()
        self.model.eval()

    def process(self, img_rgb_uint8: np.ndarray, self_adapt: bool = False) -> np.ndarray:
        x_np = img_rgb_uint8.astype(np.float32) / 255.0
        x_tensor = torch.from_numpy(x_np).permute(2, 0, 1).unsqueeze(0).to(self.device)

        if self_adapt:
            self.adapt_single_image_zero_reference(x_tensor, steps=12)

        with torch.no_grad():
            out_tensor, _, _ = self.model(
                x_tensor,
                use_glare_mask=self.use_glare_mask,
                tau_glare=self.tau_glare,
                beta=self.beta,
                luminance_gate=self.luminance_gate,
            )

        out_np = (out_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)

        if self.apply_bilateral:
            out_np = cv2.bilateralFilter(
                out_np,
                d=self.bilateral_d,
                sigmaColor=self.bilateral_sigma,
                sigmaSpace=self.bilateral_sigma,
            )

        return out_np