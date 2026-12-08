from dataclasses import dataclass
from typing import Optional, Tuple, Dict
import numpy as np


@dataclass
class PlateSample:
    image_id: str
    img_rgb: np.ndarray                               # Input RGB image (H, W, 3)
    orig_shape: Tuple[int, int]                       # (H_orig, W_orig) where bbox/corners are defined
    clean_rgb: Optional[np.ndarray]                   # Full-reference RGB when decimated from clean source
    gt_text_full: str                                 # Full plate string (e.g., "皖A88990")
    gt_text_alnum: str                                # Alphanumeric substring (e.g., "A88990")
    bbox_xyxy: Optional[Tuple[int, int, int, int]]    # (x1, y1, x2, y2) in orig_shape coordinates
    corners_tl_tr_br_bl: Optional[np.ndarray]         # (4, 2) float32 ordered [TL, TR, BR, BL]
    metadata: Dict[str, object]