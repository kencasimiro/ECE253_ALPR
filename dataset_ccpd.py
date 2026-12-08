import os
import glob
import cv2
import numpy as np
from typing import Dict, Optional
from torch.utils.data import Dataset

from dataset_common import PlateSample


CCPD_PROVINCES = [
    "皖", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑", "苏", "浙",
    "京", "闽", "赣", "鲁", "豫", "鄂", "湘", "粤", "桂", "琼", "川", "贵",
    "云", "藏", "陕", "甘", "青", "宁", "新", "警", "学", "O"
]

CCPD_ALPHABETS = [
    "A", "B", "C", "D", "E", "F", "G", "H", "J", "K", "L", "M", "N", "P",
    "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z", "O"
]

CCPD_ADS = [
    "A", "B", "C", "D", "E", "F", "G", "H", "J", "K", "L", "M", "N", "P",
    "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z", "0", "1", "2", "3",
    "4", "5", "6", "7", "8", "9", "O"
]


def parse_ccpd_filename(filepath: str) -> Dict:
    stem = os.path.splitext(os.path.basename(filepath))[0]
    parts = stem.split("-")
    if len(parts) < 7:
        raise ValueError(f"Invalid CCPD filename format: {filepath}")

    area_ratio = float(parts[0])
    h_tilt, v_tilt = [float(x) for x in parts[1].split("_")]

    tl_str, br_str = parts[2].split("_")
    x1, y1 = [int(v) for v in tl_str.split("&")]
    x2, y2 = [int(v) for v in br_str.split("&")]

    verts_raw = [[float(c) for c in pt.split("&")] for pt in parts[3].split("_")]
    br, bl, tl, tr = verts_raw[0], verts_raw[1], verts_raw[2], verts_raw[3]
    corners_tl_tr_br_bl = np.array([tl, tr, br, bl], dtype=np.float32)

    char_indices = [int(idx) for idx in parts[4].split("_")]
    prov_char = CCPD_PROVINCES[char_indices[0]]
    alpha_char = CCPD_ALPHABETS[char_indices[1]]
    ad_chars = "".join(CCPD_ADS[i] for i in char_indices[2:])

    return {
        "area_ratio": area_ratio,
        "h_tilt": h_tilt,
        "v_tilt": v_tilt,
        "bbox_xyxy": (x1, y1, x2, y2),
        "corners_tl_tr_br_bl": corners_tl_tr_br_bl,
        "gt_text_full": f"{prov_char}{alpha_char}{ad_chars}",
        "gt_text_alnum": f"{alpha_char}{ad_chars}",
        "brightness": float(parts[5]),
        "blurriness": float(parts[6]),
    }


def _extract_filename_brightness(filepath: str) -> float:
    stem = os.path.splitext(os.path.basename(filepath))[0]
    return float(stem.split("-")[5])


class CCPDDataset(Dataset):
    """
    Loader for CCPD2019 subsets (`ccpd_db`, `ccpd_blur`, `ccpd_fn`).
    `use_orig_as_ref=True` supplies the original full-resolution CCPD frame
    as `clean_rgb` so PSNR and SSIM are always computed.
    """
    def __init__(
        self,
        subset_dir: str,
        subset_name: str = "CCPD",
        max_samples: int = 500,
        decimation_factor: int = 2,
        max_brightness: Optional[float] = None,
        use_orig_as_ref: bool = True,
        seed: int = 253,
    ):
        self.subset_dir = subset_dir
        self.subset_name = subset_name
        self.decimation_factor = decimation_factor
        self.use_orig_as_ref = use_orig_as_ref

        all_files = sorted(
            glob.glob(os.path.join(subset_dir, "**", "*.jpg"), recursive=True)
            + glob.glob(os.path.join(subset_dir, "**", "*.png"), recursive=True)
        )
        valid_files = [
            p for p in all_files
            if len(os.path.splitext(os.path.basename(p))[0].split("-")) >= 7
        ]

        if max_brightness is not None:
            dark_files = [p for p in valid_files if _extract_filename_brightness(p) <= max_brightness]
            if dark_files:
                print(
                    f"[CCPDDataset] {subset_name}: filtered {len(dark_files)}/{len(valid_files)} "
                    f"dark frames (brightness <= {max_brightness})."
                )
                valid_files = dark_files

        if len(valid_files) > max_samples:
            rng = np.random.default_rng(seed)
            indices = np.sort(rng.choice(len(valid_files), size=max_samples, replace=False))
            self.image_paths = [valid_files[i] for i in indices]
        else:
            self.image_paths = valid_files

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> PlateSample:
        path = self.image_paths[idx]
        bgr = cv2.imread(path)
        if bgr is None:
            raise RuntimeError(f"Failed to read CCPD image: {path}")
        rgb_orig = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        orig_h, orig_w = rgb_orig.shape[:2]

        parsed = parse_ccpd_filename(path)

        if self.decimation_factor > 1:
            img_in = cv2.resize(
                rgb_orig,
                (orig_w // self.decimation_factor, orig_h // self.decimation_factor),
                interpolation=cv2.INTER_AREA,
            )
        else:
            img_in = rgb_orig.copy()

        clean_ref = rgb_orig if self.use_orig_as_ref else None

        return PlateSample(
            image_id=os.path.basename(path),
            img_rgb=img_in,
            orig_shape=(orig_h, orig_w),
            clean_rgb=clean_ref,
            gt_text_full=parsed["gt_text_full"],
            gt_text_alnum=parsed["gt_text_alnum"],
            bbox_xyxy=parsed["bbox_xyxy"],
            corners_tl_tr_br_bl=parsed["corners_tl_tr_br_bl"],
            metadata={
                "subset": self.subset_name,
                "h_tilt": parsed["h_tilt"],
                "v_tilt": parsed["v_tilt"],
                "brightness": parsed["brightness"],
                "blurriness": parsed["blurriness"],
            },
        )