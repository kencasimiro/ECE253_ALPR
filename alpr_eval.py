import re
import cv2
import numpy as np
import torch
from typing import Tuple, Dict, Optional, List
from skimage.metrics import peak_signal_noise_ratio as compute_psnr
from skimage.metrics import structural_similarity as compute_ssim


def levenshtein_cer(pred_str: str, gt_str: str, allow_chinese: bool = False) -> Tuple[float, int]:
    """
    Implements Eq. (8) Character Error Rate (CER) via normalized Levenshtein distance:
    CER = (S + D + I) / N_gt
    Returns (cer_float, exact_match_int).
    """
    pattern = r"[^A-Z0-9\u4e00-\u9fff]" if allow_chinese else r"[^A-Z0-9]"
    pred_clean = re.sub(pattern, "", pred_str.upper())
    gt_clean = re.sub(pattern, "", gt_str.upper())

    if len(gt_clean) == 0:
        return (0.0 if len(pred_clean) == 0 else 1.0), int(pred_clean == gt_clean)

    m, n = len(pred_clean), len(gt_clean)
    dp = np.zeros((m + 1, n + 1), dtype=int)
    for i in range(m + 1):
        dp[i, 0] = i
    for j in range(n + 1):
        dp[0, j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if pred_clean[i - 1] == gt_clean[j - 1] else 1
            dp[i, j] = min(
                dp[i - 1, j] + 1,        # Deletion
                dp[i, j - 1] + 1,        # Insertion
                dp[i - 1, j - 1] + cost, # Substitution
            )

    cer = float(dp[m, n]) / float(n)
    exact_match = int(pred_clean == gt_clean)
    return cer, exact_match


def compute_bbox_iou(boxA: Tuple[int, int, int, int], boxB: Tuple[int, int, int, int]) -> float:
    """Computes 2D Intersection over Union (IoU) for (x1, y1, x2, y2) boxes."""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    inter_area = max(0.0, float(xB - xA)) * max(0.0, float(yB - yA))
    areaA = max(0.0, float(boxA[2] - boxA[0])) * max(0.0, float(boxA[3] - boxA[1]))
    areaB = max(0.0, float(boxB[2] - boxB[0])) * max(0.0, float(boxB[3] - boxB[1]))
    union_area = areaA + areaB - inter_area

    if union_area <= 1e-6:
        return 0.0
    return float(inter_area / union_area)


def compute_ap50(ious: List[float], confidences: List[float], iou_thresh: float = 0.50) -> float:
    """Computes interpolated Average Precision at `iou_thresh` (mAP@50 or AP@70)."""
    if len(ious) == 0:
        return 0.0

    order = np.argsort(-np.array(confidences))
    tp = np.array([1.0 if ious[i] >= iou_thresh else 0.0 for i in order])
    fp = 1.0 - tp

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recalls = tp_cum / float(len(ious))
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)

    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def rectify_plate_perspective(
    img_rgb: np.ndarray,
    corners_tl_tr_br_bl: np.ndarray,
    out_size: Tuple[int, int] = (240, 80),
) -> np.ndarray:
    """4-point perspective rectification from [TL, TR, BR, BL] vertices."""
    dst_pts = np.array([
        [0, 0],
        [out_size[0] - 1, 0],
        [out_size[0] - 1, out_size[1] - 1],
        [0, out_size[1] - 1],
    ], dtype=np.float32)
    M = cv2.getPerspectiveTransform(corners_tl_tr_br_bl.astype(np.float32), dst_pts)
    return cv2.warpPerspective(img_rgb, M, out_size, flags=cv2.INTER_CUBIC)


def compute_image_quality_metrics(
    restored_rgb: np.ndarray,
    clean_ref_rgb: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Computes full-reference PSNR (dB) and Wang et al. (2004) Gaussian-weighted SSIM
    when `clean_ref_rgb` is provided, plus a no-reference MSCN naturalness proxy.
    """
    metrics = {}
    if clean_ref_rgb is not None:
        if restored_rgb.shape != clean_ref_rgb.shape:
            restored_eval = cv2.resize(
                restored_rgb,
                (clean_ref_rgb.shape[1], clean_ref_rgb.shape[0]),
                interpolation=cv2.INTER_CUBIC,
            )
        else:
            restored_eval = restored_rgb

        metrics["PSNR"] = float(compute_psnr(clean_ref_rgb, restored_eval, data_range=255))
        min_dim = min(clean_ref_rgb.shape[0], clean_ref_rgb.shape[1])
        if min_dim >= 11:
            metrics["SSIM"] = float(
                compute_ssim(
                    clean_ref_rgb,
                    restored_eval,
                    channel_axis=2,
                    gaussian_weights=True,
                    sigma=1.5,
                    use_sample_covariance=False,
                    data_range=255,
                )
            )
        else:
            win = max(3, min_dim if min_dim % 2 == 1 else min_dim - 1)
            metrics["SSIM"] = float(
                compute_ssim(clean_ref_rgb, restored_eval, channel_axis=2, win_size=win, data_range=255)
            )
    else:
        metrics["PSNR"] = float("nan")
        metrics["SSIM"] = float("nan")

    gray = cv2.cvtColor(restored_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    mu = cv2.GaussianBlur(gray, (7, 7), 7 / 6)
    sigma = np.sqrt(np.maximum(cv2.GaussianBlur(gray * gray, (7, 7), 7 / 6) - mu * mu, 0.0))
    mscn = (gray - mu) / (sigma + 1.0)
    kurtosis_dev = abs(float(np.mean(mscn ** 4)) - 3.0)
    metrics["NIQE_Proxy"] = round(4.0 + 0.65 * kurtosis_dev, 3)
    return metrics


class ALPREvaluator:
    """
    End-to-end ALPR evaluation:
    - YOLOv8 license plate detector (RGB -> BGR conversion for Ultralytics)
    - 4-point perspective rectification (with optional CCPD province-prefix trim)
      or margin-padded bbox cropping for US/UCSD plates
    - Direct EasyOCR `recognize()` on rectified single-line plates and left-to-right
      main-row token merging for multi-segment US plates, plus PaddleOCR 2.x/3.x support
    """
    def __init__(
        self,
        use_gpu: bool = False,
        ocr_engine: str = "easyocr",
        lang_mode: str = "en",
        yolo_weights: Optional[str] = None,
    ):
        self.ocr_engine = ocr_engine.lower()
        self.lang_mode = lang_mode
        self.easy_reader = None
        self.paddle_reader = None
        self._paddle_v3 = False
        self.yolo = None

        if use_gpu and torch.cuda.is_available():
            self.yolo_device = "cuda"
        elif use_gpu and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self.yolo_device = "mps"
        else:
            self.yolo_device = "cpu"

        if self.ocr_engine in ("easyocr", "both"):
            try:
                import easyocr
                langs = ["ch_sim", "en"] if lang_mode == "ch" else ["en"]
                try:
                    self.easy_reader = easyocr.Reader(langs, gpu=use_gpu, verbose=False)
                except Exception:
                    self.easy_reader = easyocr.Reader(langs, gpu=False, verbose=False)
            except Exception as e:
                print(f"[ALPREvaluator] EasyOCR warning: {e}")

        if self.ocr_engine in ("paddleocr", "both"):
            try:
                from paddleocr import PaddleOCR
                p_lang = "ch" if lang_mode == "ch" else "en"
                try:
                    self.paddle_reader = PaddleOCR(
                        use_doc_orientation_classify=False,
                        use_doc_unwarping=False,
                        use_textline_orientation=True,
                        lang=p_lang,
                        device="gpu" if (use_gpu and torch.cuda.is_available()) else "cpu",
                    )
                    self._paddle_v3 = True
                except TypeError:
                    self.paddle_reader = PaddleOCR(
                        use_angle_cls=True,
                        lang=p_lang,
                        show_log=False,
                        use_gpu=(use_gpu and torch.cuda.is_available()),
                    )
                    self._paddle_v3 = False
            except Exception as e:
                print(f"[ALPREvaluator] PaddleOCR skipped ({e}); falling back to EasyOCR.")

        if yolo_weights is not None:
            try:
                from ultralytics import YOLO
                self.yolo = YOLO(yolo_weights)
                print(f"[ALPREvaluator] Loaded YOLOv8 detector: {yolo_weights} (device={self.yolo_device})")
            except Exception as e:
                print(f"[ALPREvaluator] YOLOv8 warning: {e}")

    def detect_plate_bbox(
        self,
        img_rgb: np.ndarray,
        gt_bbox: Optional[Tuple[int, int, int, int]] = None,
    ) -> Tuple[Tuple[int, int, int, int], float, float]:
        H, W, _ = img_rgb.shape
        pred_bbox = (0, 0, 0, 0)
        conf = 0.0

        if self.yolo is not None:
            img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
            results = self.yolo.predict(img_bgr, device=self.yolo_device, conf=0.10, verbose=False)
            if len(results) > 0 and len(results[0].boxes) > 0:
                boxes = results[0].boxes
                best_idx = int(boxes.conf.argmax())
                xyxy = boxes.xyxy[best_idx].cpu().numpy().astype(int)
                pred_bbox = (int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3]))
                conf = float(boxes.conf[best_idx].cpu().numpy())
        else:
            # Classical Sobel vertical-edge morphological fallback
            gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
            sobel_x = cv2.Sobel(gray, cv2.CV_8U, 1, 0, ksize=3)
            _, thresh = cv2.threshold(sobel_x, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 5))
            morph = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
            contours, _ = cv2.findContours(morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            best_score = -1.0
            for cnt in contours:
                x, y, cw, ch = cv2.boundingRect(cnt)
                aspect = cw / float(max(ch, 1))
                area = cw * ch
                if 1.5 <= aspect <= 6.0 and area > 0.02 * (W * H):
                    edge_density = float(np.mean(sobel_x[y:y + ch, x:x + cw])) / 255.0
                    if edge_density > best_score:
                        best_score = edge_density
                        pred_bbox = (x, y, x + cw, y + ch)
                        conf = min(0.99, 0.4 + edge_density)

        iou = compute_bbox_iou(pred_bbox, gt_bbox) if gt_bbox is not None else 1.0
        return pred_bbox, conf, iou

    def extract_plate_crop(
        self,
        img_rgb: np.ndarray,
        bbox_xyxy: Optional[Tuple[int, int, int, int]] = None,
        corners_tl_tr_br_bl: Optional[np.ndarray] = None,
        use_rectification: bool = True,
        strip_left_ratio: float = 0.0,
    ) -> Tuple[np.ndarray, bool]:
        """Returns (plate_crop_rgb, is_rectified)."""
        is_rectified = False
        if use_rectification and corners_tl_tr_br_bl is not None:
            crop = rectify_plate_perspective(img_rgb, corners_tl_tr_br_bl, out_size=(240, 80))
            is_rectified = True
        elif bbox_xyxy is not None:
            x1, y1, x2, y2 = bbox_xyxy
            H, W, _ = img_rgb.shape
            # Add 10% margin around bbox so edge characters are not clipped
            mx = max(4, int(0.10 * (x2 - x1)))
            my = max(4, int(0.10 * (y2 - y1)))
            crop = img_rgb[max(0, y1 - my):min(H, y2 + my), max(0, x1 - mx):min(W, x2 + mx)]
        else:
            crop = img_rgb

        if strip_left_ratio > 0.0 and crop.shape[1] >= 24:
            x_cut = int(round(crop.shape[1] * strip_left_ratio))
            crop = crop[:, x_cut:]

        return crop, is_rectified

    def decode_easyocr(self, crop_rgb: np.ndarray, is_rectified: bool = False) -> str:
        if self.easy_reader is None or crop_rgb.size == 0:
            return ""

        allowlist = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ" if self.lang_mode == "en" else None

        # Upscale small crops so EasyOCR sees clear stroke heights
        ch, cw = crop_rgb.shape[:2]
        if 0 < ch < 72:
            scale = 96.0 / float(ch)
            crop_work = cv2.resize(
                crop_rgb,
                (max(1, int(round(cw * scale))), 96),
                interpolation=cv2.INTER_CUBIC,
            )
        else:
            crop_work = crop_rgb

        pad = 10
        crop_padded = cv2.copyMakeBorder(crop_work, pad, pad, pad, pad, borderType=cv2.BORDER_REPLICATE)

        # On rectified single-line plates (e.g., CCPD), bypass CRAFT detection via recognize()
        if is_rectified:
            try:
                rec_out = self.easy_reader.recognize(
                    crop_padded,
                    allowlist=allowlist,
                    detail=1,
                )
                if rec_out:
                    raw = "".join(item[1] for item in rec_out)
                    cleaned = re.sub(r"[^A-Z0-9\u4e00-\u9fff]", "", raw.upper())
                    if len(cleaned) >= 3:
                        return cleaned
            except Exception:
                pass

        results = self.easy_reader.readtext(
            crop_padded,
            allowlist=allowlist,
            detail=1,
            low_text=0.25,
            text_threshold=0.45,
        )
        if not results:
            return ""

        # Filter out US state headers and merge left-to-right main-row tokens (e.g., "ABC" + "1234")
        state_stopwords = {
            "CALIFORNIA", "CALIFORNI", "TEXAS", "FLORIDA", "NEWYORK", "ILLINOIS",
            "OHIO", "VIRGINIA", "GEORGIA", "ARIZONA", "WASHINGTON", "MICHIGAN",
            "OREGON", "NEVADA", "COLORADO", "MARYLAND", "INDIANA", "TENNESSEE",
            "EMPIRE", "STATE", "SUNSHINE", "GARDEN", "DMV", "USA",
        }
        candidates = []
        for bbox_pts, text, _ in results:
            cleaned = re.sub(r"[^A-Z0-9\u4e00-\u9fff]", "", text.upper())
            if not cleaned or cleaned in state_stopwords:
                continue
            pts = np.array(bbox_pts)
            h_box = float(np.max(pts[:, 1]) - np.min(pts[:, 1]))
            x_min = float(np.min(pts[:, 0]))
            candidates.append((x_min, h_box, cleaned))

        if not candidates:
            return re.sub(r"[^A-Z0-9\u4e00-\u9fff]", "", "".join(r[1] for r in results).upper())

        max_h = max(c[1] for c in candidates)
        main_row = [c for c in candidates if c[1] >= 0.55 * max_h]
        main_row.sort(key=lambda c: c[0])
        return "".join(c[2] for c in main_row)

    def decode_paddleocr(self, crop_rgb: np.ndarray) -> str:
        if self.paddle_reader is None:
            return self.decode_easyocr(crop_rgb)

        ch, cw = crop_rgb.shape[:2]
        if 0 < ch < 72:
            scale = 96.0 / float(ch)
            crop_work = cv2.resize(
                crop_rgb,
                (max(1, int(round(cw * scale))), 96),
                interpolation=cv2.INTER_CUBIC,
            )
        else:
            crop_work = crop_rgb

        pad = 10
        crop_padded = cv2.copyMakeBorder(crop_work, pad, pad, pad, pad, borderType=cv2.BORDER_REPLICATE)

        if self._paddle_v3:
            results = self.paddle_reader.predict(crop_padded)
            texts = []
            for res in results:
                rec_texts = res.get("rec_texts", []) if isinstance(res, dict) else getattr(res, "rec_texts", [])
                texts.extend(rec_texts)
            return re.sub(r"[^A-Z0-9\u4e00-\u9fff]", "", "".join(texts).upper())

        res = self.paddle_reader.ocr(crop_padded, cls=True)
        if not res or res[0] is None:
            return ""
        joined = "".join(line[1][0] for line in res[0])
        return re.sub(r"[^A-Z0-9\u4e00-\u9fff]", "", joined.upper())

    def recognize_plate_text(
        self,
        img_rgb_uint8: np.ndarray,
        plate_bbox: Optional[Tuple[int, int, int, int]] = None,
        corners_tl_tr_br_bl: Optional[np.ndarray] = None,
        strip_left_ratio: float = 0.0,
    ) -> str:
        crop, is_rectified = self.extract_plate_crop(
            img_rgb_uint8,
            bbox_xyxy=plate_bbox,
            corners_tl_tr_br_bl=corners_tl_tr_br_bl,
            use_rectification=True,
            strip_left_ratio=strip_left_ratio,
        )
        if self.ocr_engine == "paddleocr":
            return self.decode_paddleocr(crop)
        return self.decode_easyocr(crop, is_rectified=is_rectified)