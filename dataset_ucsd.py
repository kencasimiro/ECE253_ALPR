import os
import csv
import json
import glob
import cv2
import numpy as np
from typing import List, Optional, Dict
from torch.utils.data import Dataset

from dataset_common import PlateSample


class UCSDFieldDataset(Dataset):
    """
    Loads the UC San Diego nighttime parking structure dataset (Gilman, Hopkins, Pangea).
    Supports an `annotations.csv` / `annotations.json` manifest or filename convention
    `<PLATE>_<LOCATION>_<ID>.jpg`. Automatically loads paired full-resolution reference
    images from `clean/` when present, or falls back to the input frame if `force_full_ref=True`.
    """
    def __init__(
        self,
        root_dir: str,
        manifest_path: Optional[str] = None,
        force_full_ref: bool = True,
    ):
        self.root_dir = root_dir
        self.force_full_ref = force_full_ref
        self.records: List[Dict] = []

        if manifest_path is None:
            default_csv = os.path.join(root_dir, "annotations.csv")
            default_json = os.path.join(root_dir, "annotations.json")
            if os.path.exists(default_csv):
                manifest_path = default_csv
            elif os.path.exists(default_json):
                manifest_path = default_json

        if manifest_path and os.path.exists(manifest_path):
            if manifest_path.endswith(".json"):
                with open(manifest_path, "r", encoding="utf-8") as f:
                    self.records = json.load(f)
            elif manifest_path.endswith(".csv"):
                with open(manifest_path, "r", encoding="utf-8") as f:
                    self.records = list(csv.DictReader(f))
        else:
            img_paths = sorted(
                glob.glob(os.path.join(root_dir, "*.jpg"))
                + glob.glob(os.path.join(root_dir, "*.png"))
                + glob.glob(os.path.join(root_dir, "*.jpeg"))
            )
            for p in img_paths:
                fname = os.path.basename(p)
                stem = os.path.splitext(fname)[0]
                tokens = stem.split("_")
                self.records.append({
                    "filename": fname,
                    "clean_filename": os.path.join("clean", fname),
                    "plate_text": tokens[0].upper(),
                    "location": tokens[1] if len(tokens) > 1 else "UCSD",
                })

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> PlateSample:
        rec = self.records[idx]
        img_path = os.path.join(self.root_dir, rec["filename"])
        bgr = cv2.imread(img_path)
        if bgr is None:
            raise RuntimeError(f"Could not read UCSD image: {img_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        orig_h, orig_w = rgb.shape[:2]

        clean_rgb = None
        clean_rel = rec.get("clean_filename") or os.path.join("clean", rec["filename"])
        clean_path = os.path.join(self.root_dir, clean_rel)
        if os.path.exists(clean_path):
            clean_bgr = cv2.imread(clean_path)
            if clean_bgr is not None:
                clean_rgb = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2RGB)

        if clean_rgb is None and self.force_full_ref:
            clean_rgb = rgb.copy()

        bbox = None
        if all(k in rec and rec[k] != "" for k in ("x1", "y1", "x2", "y2")):
            bbox = (int(rec["x1"]), int(rec["y1"]), int(rec["x2"]), int(rec["y2"]))

        corners = None
        corner_keys = ("tl_x", "tl_y", "tr_x", "tr_y", "br_x", "br_y", "bl_x", "bl_y")
        if all(k in rec and rec[k] != "" for k in corner_keys):
            corners = np.array([
                [float(rec["tl_x"]), float(rec["tl_y"])],
                [float(rec["tr_x"]), float(rec["tr_y"])],
                [float(rec["br_x"]), float(rec["br_y"])],
                [float(rec["bl_x"]), float(rec["bl_y"])],
            ], dtype=np.float32)

        gt_text = str(rec["plate_text"]).strip().upper()
        return PlateSample(
            image_id=rec["filename"],
            img_rgb=rgb,
            orig_shape=(orig_h, orig_w),
            clean_rgb=clean_rgb,
            gt_text_full=gt_text,
            gt_text_alnum=gt_text,
            bbox_xyxy=bbox,
            corners_tl_tr_br_bl=corners,
            metadata={"location": rec.get("location", "UCSD")},
        )