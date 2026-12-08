import cv2
import numpy as np
from typing import Tuple, Dict


def create_pillbox_psf(radius: float, size: int = None) -> np.ndarray:
    """
    Generates a normalized 2D circular pillbox Point Spread Function (PSF):
    h_R(x) = (1 / (pi * R^2)) * I(||x||_2 <= R)
    """
    if radius <= 0.5:
        psf = np.zeros((3, 3), dtype=np.float32)
        psf[1, 1] = 1.0
        return psf

    if size is None:
        size = int(2 * np.ceil(radius) + 3)
        if size % 2 == 0:
            size += 1

    center = size // 2
    y, x = np.ogrid[-center:size - center, -center:size - center]
    dist_sq = x * x + y * y

    psf = np.clip(radius + 0.5 - np.sqrt(dist_sq), 0.0, 1.0).astype(np.float32)
    psf_sum = psf.sum()
    if psf_sum > 0:
        psf /= psf_sum
    return psf


def forward_degradation_model(
    img_rgb_uint8: np.ndarray,
    gamma: float = 2.2,
    defocus_radius: float = 3.0,
    decimation_factor: int = 2,
    shot_noise_alpha: float = 60.0,
    read_noise_sigma: float = 25.0,
    add_headlight_glare: bool = False,
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Implements Eq. (3) forward degradation cascade:
    y(x) = Clip( [(x(x)^gamma * h_R(x)) down_M] + eta_shot(x_tilde) + eta_read )
    """
    rng = np.random.default_rng(seed)
    x = img_rgb_uint8.astype(np.float32) / 255.0
    H, W, _ = x.shape

    # 1. Non-linear low-light compression
    x_low = np.power(np.clip(x, 0.0, 1.0), gamma)

    # Optional localized headlight glare on retroreflective sheeting
    if add_headlight_glare:
        yy, xx = np.mgrid[0:H, 0:W]
        cy, cx = int(H * 0.52), int(W * 0.68)
        glare_spot = 0.88 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * (0.18 * W) ** 2))
        x_low = np.clip(x_low + glare_spot[..., None], 0.0, 1.0)

    # 2. Optical defocus blur with pillbox PSF
    psf = create_pillbox_psf(defocus_radius)
    x_blur = cv2.filter2D(x_low, -1, psf, borderType=cv2.BORDER_REFLECT)

    # 3. Multirate spatial decimation
    if decimation_factor > 1:
        new_w = max(1, W // decimation_factor)
        new_h = max(1, H // decimation_factor)
        x_tilde = cv2.resize(x_blur, (new_w, new_h), interpolation=cv2.INTER_AREA)
    else:
        x_tilde = x_blur

    # 4. Signal-dependent Poisson shot noise
    if shot_noise_alpha is not None and shot_noise_alpha > 0:
        lam = np.clip(shot_noise_alpha * x_tilde, 0.0, None)
        eta_shot = (rng.poisson(lam).astype(np.float32) / shot_noise_alpha) - x_tilde
    else:
        eta_shot = 0.0

    # 5. Additive Gaussian readout noise
    sigma_norm = read_noise_sigma / 255.0
    eta_read = rng.normal(0.0, sigma_norm, size=x_tilde.shape).astype(np.float32)

    # 6. ADC clipping
    y = np.clip(x_tilde + eta_shot + eta_read, 0.0, 1.0)
    y_uint8 = (y * 255.0).round().astype(np.uint8)

    meta = {
        "gamma": gamma,
        "defocus_radius": defocus_radius,
        "decimation_factor": decimation_factor,
        "read_noise_sigma": read_noise_sigma,
        "shot_noise_alpha": shot_noise_alpha,
    }
    return y_uint8, meta


def generate_synthetic_california_plate(
    plate_text: str = "8XJM924",
    width: int = 320,
    height: int = 160,
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """
    Generates a synthetic California retroreflective license plate on a dark bumper.
    Returns (rgb_image_uint8, plate_bbox_xyxy).
    """
    canvas = np.full((height, width, 3), 28, dtype=np.uint8)
    x1, y1, x2, y2 = int(width * 0.12), int(height * 0.18), int(width * 0.88), int(height * 0.82)

    cv2.rectangle(canvas, (x1, y1), (x2, y2), (236, 238, 242), thickness=-1)
    cv2.rectangle(canvas, (x1 + 3, y1 + 3), (x2 - 3, y2 - 3), (30, 65, 160), thickness=2)

    cv2.putText(
        canvas, "CALIFORNIA",
        (x1 + int((x2 - x1) * 0.23), y1 + 24),
        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (185, 30, 35), 2, cv2.LINE_AA,
    )
    cv2.putText(
        canvas, plate_text,
        (x1 + 18, y2 - 22),
        cv2.FONT_HERSHEY_SIMPLEX, 1.38, (22, 38, 115), 3, cv2.LINE_AA,
    )
    return canvas, (x1, y1, x2, y2)