import os
import urllib.request
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import List, Dict, Optional, Tuple

from dataset_common import PlateSample
from stage1_restoration import Stage1Classical, Stage1ZeroDCE
from stage2_restoration import Stage2Classical, Stage2SwinIR
from alpr_eval import (
    ALPREvaluator,
    levenshtein_cer,
    compute_image_quality_metrics,
    compute_ap50,
)


ZERO_DCE_WEIGHTS_URL = (
    "https://github.com/Li-Chongyi/Zero-DCE/raw/master/Zero-DCE_code/snapshots/Epoch99.pth"
)
YOLO_PLATE_WEIGHTS_URL = (
    "https://huggingface.co/Koushim/yolov8-license-plate-detection/resolve/main/best.pt"
)


def download_zerodce_checkpoint(save_dir: str = "checkpoints") -> str:
    """Downloads the official Zero-DCE Epoch99.pth checkpoint if not present locally."""
    os.makedirs(save_dir, exist_ok=True)
    ckpt_path = os.path.join(save_dir, "ZeroDCE_Epoch99.pth")
    if not os.path.exists(ckpt_path):
        try:
            print(f"[Checkpoints] Downloading Zero-DCE weights to {ckpt_path}...")
            urllib.request.urlretrieve(ZERO_DCE_WEIGHTS_URL, ckpt_path)
            print("[Checkpoints] Zero-DCE download complete.")
        except Exception as e:
            print(f"[Checkpoints] Could not download Zero-DCE weights ({e}); falling back to self-adaptation.")
            return ""
    return ckpt_path


def download_yolo_plate_weights(save_dir: str = "checkpoints") -> str:
    """Downloads a pretrained YOLOv8n license plate detector checkpoint if not present locally."""
    os.makedirs(save_dir, exist_ok=True)
    ckpt_path = os.path.join(save_dir, "yolov8n_plate.pt")
    if not os.path.exists(ckpt_path):
        try:
            print(f"[Checkpoints] Downloading YOLOv8n plate detector weights to {ckpt_path}...")
            urllib.request.urlretrieve(YOLO_PLATE_WEIGHTS_URL, ckpt_path)
            print("[Checkpoints] YOLOv8n plate weights download complete.")
        except Exception as e:
            print(f"[Checkpoints] Could not download YOLOv8 plate weights ({e}); falling back to Sobel heuristic.")
            return ""
    return ckpt_path


class DualStageALPRBenchmark:
    """Executes all 10 experimental pipelines defined in Table 1."""
    def __init__(
        self,
        upsample_factor: int = 2,
        defocus_radius: float = 1.2,
        zerodce_ckpt: Optional[str] = None,
        swinir_model: Optional[object] = None,
        device: Optional[str] = None,
    ):
        self.M = upsample_factor
        self.R = defocus_radius
        has_ckpt = bool(zerodce_ckpt and os.path.exists(zerodce_ckpt))
        self.self_adapt_zerodce = not has_ckpt

        # Stage 1 modules
        self.s1_conv = Stage1Classical(wavelet="db4", level=2, clahe_clip=2.2, unsharp_amount=0.5)
        self.s1_ai_base = Stage1ZeroDCE(
            checkpoint_path=zerodce_ckpt if has_ckpt else None,
            use_glare_mask=False,
            luminance_gate=None,
            apply_bilateral=False,
            device=device,
        )
        self.s1_ai_ours = Stage1ZeroDCE(
            checkpoint_path=zerodce_ckpt if has_ckpt else None,
            use_glare_mask=True,
            tau_glare=0.80,
            beta=15.0,
            luminance_gate=0.42,
            apply_bilateral=True,
            bilateral_d=3,
            bilateral_sigma=15.0,
            device=device,
        )

        # Stage 2 modules
        self.s2_conv_base = Stage2Classical(
            upsample_factor=self.M,
            defocus_radius=self.R,
            fixed_k_nsr=0.035,
            use_stroke_booster=False,
        )
        self.s2_conv_ours = Stage2Classical(
            upsample_factor=self.M,
            defocus_radius=self.R,
            fixed_k_nsr=0.035,
            kappa=18.0,
            k_min=0.035,
            k_max=0.20,
            use_stroke_booster=True,
            lambda_stroke=0.06,
        )
        self.s2_ai_ours = Stage2SwinIR(
            scale=4,
            swinir_model=swinir_model,
            tile_size=128,
            tile_overlap=16,
            high_boost_gain=0.25,
        )

    def run_all_pipelines(self, degraded_rgb: np.ndarray) -> Dict[str, np.ndarray]:
        outputs: Dict[str, np.ndarray] = {}
        H_deg, W_deg, _ = degraded_rgb.shape
        target_wh = (W_deg * self.M, H_deg * self.M)

        # 1. Control baseline
        outputs["Baseline-Raw"] = cv2.resize(degraded_rgb, target_wh, interpolation=cv2.INTER_NEAREST)

        # 2. Stage 1 only
        s1_conv_sharp, sigma_hat_n = self.s1_conv.process(degraded_rgb, apply_unsharp=True)
        outputs["S1-Conv"] = cv2.resize(s1_conv_sharp, target_wh, interpolation=cv2.INTER_LINEAR)

        s1_ai_base_img = self.s1_ai_base.process(degraded_rgb, self_adapt=self.self_adapt_zerodce)
        outputs["S1-AI-Base"] = cv2.resize(s1_ai_base_img, target_wh, interpolation=cv2.INTER_LINEAR)

        s1_ai_ours_img = self.s1_ai_ours.process(degraded_rgb, self_adapt=self.self_adapt_zerodce)
        outputs["S1-AI-Ours"] = cv2.resize(s1_ai_ours_img, target_wh, interpolation=cv2.INTER_LINEAR)

        # 3. Stage 2 only
        outputs["S2-Conv"] = self.s2_conv_base.process(degraded_rgb, sigma_hat_n=None)
        outputs["S2-Conv-Ours"] = self.s2_conv_ours.process(degraded_rgb, sigma_hat_n=None)
        outputs["S2-AI-Ours"] = self.s2_ai_ours.process(degraded_rgb, target_scale=self.M)

        # 4. Combined cascades
        s1_conv_nosharp, _ = self.s1_conv.process(degraded_rgb, apply_unsharp=False)
        outputs["Cascade-A"] = self.s2_conv_ours.process(s1_conv_nosharp, sigma_hat_n=sigma_hat_n)

        s2_first_img = self.s2_conv_base.process(degraded_rgb, sigma_hat_n=None)
        cascade_b_img, _ = self.s1_conv.process(s2_first_img, apply_unsharp=True)
        outputs["Cascade-B"] = cascade_b_img

        outputs["Hybrid-AI"] = self.s2_ai_ours.process(s1_ai_ours_img, target_scale=self.M)
        return outputs


def scale_geometry(
    orig_shape: Tuple[int, int],
    target_shape: Tuple[int, int],
    bbox_xyxy: Optional[Tuple[int, int, int, int]],
    corners: Optional[np.ndarray],
):
    """Scales ground-truth bbox and 4-corner polygon from orig_shape into target_shape."""
    sy = target_shape[0] / float(orig_shape[0])
    sx = target_shape[1] / float(orig_shape[1])

    scaled_bbox = None
    if bbox_xyxy is not None:
        scaled_bbox = (
            int(round(bbox_xyxy[0] * sx)),
            int(round(bbox_xyxy[1] * sy)),
            int(round(bbox_xyxy[2] * sx)),
            int(round(bbox_xyxy[3] * sy)),
        )

    scaled_corners = None
    if corners is not None:
        scaled_corners = corners.copy().astype(np.float32)
        scaled_corners[:, 0] *= sx
        scaled_corners[:, 1] *= sy

    return scaled_bbox, scaled_corners


def save_visual_diagnostic_strip(
    crops_by_pipe: Dict[str, Tuple[np.ndarray, str, float]],
    gt_text: str,
    save_path: str,
):
    """Saves a 2x5 visual comparison grid of rectified plate crops and OCR outputs."""
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig, axes = plt.subplots(2, 5, figsize=(16, 4.8))
    axes = axes.flatten()

    for ax, (pipe_id, (crop, pred_text, cer)) in zip(axes, crops_by_pipe.items()):
        ax.imshow(crop)
        color = "green" if cer == 0.0 else ("darkorange" if cer <= 0.35 else "crimson")
        ax.set_title(
            f"{pipe_id}\nPred: '{pred_text}' (CER={cer:.2f})",
            fontsize=8.5,
            color=color,
            fontweight="bold",
        )
        ax.axis("off")

    fig.suptitle(f"Ground Truth: {gt_text}", fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def evaluate_dataset_split(
    dataset_name: str,
    samples: List[PlateSample],
    benchmark: DualStageALPRBenchmark,
    evaluator: ALPREvaluator,
    eval_full_chinese: bool = False,
    visual_out_dir: Optional[str] = None,
    save_visual_samples: int = 0,
) -> pd.DataFrame:
    """
    Runs all 10 pipelines and aggregates metrics. Automatically omits PSNR/SSIM
    columns when `samples` have no clean ground-truth reference (e.g., CCPD/UCSD).
    """
    per_pipe_records: Dict[str, List[Dict]] = {}
    per_pipe_ious: Dict[str, List[float]] = {}
    per_pipe_confs: Dict[str, List[float]] = {}

    has_full_ref = any(s.clean_rgb is not None for s in samples)
    strip_left_ratio = 0.16 if (not eval_full_chinese and dataset_name.upper().startswith("CCPD")) else 0.0

    total = len(samples)
    for idx, sample in enumerate(samples, start=1):
        if idx == 1 or idx % 10 == 0 or idx == total:
            print(f"[{dataset_name}] Processing image {idx}/{total} ({sample.image_id})...")

        outputs = benchmark.run_all_pipelines(sample.img_rgb)
        gt_target = sample.gt_text_full if eval_full_chinese else sample.gt_text_alnum
        capture_visual = bool(visual_out_dir and idx <= save_visual_samples)
        visual_crops: Dict[str, Tuple[np.ndarray, str, float]] = {}

        for pipe_id, restored_img in outputs.items():
            iq = compute_image_quality_metrics(restored_img, sample.clean_rgb)

            scaled_bbox, scaled_corners = scale_geometry(
                sample.orig_shape,
                restored_img.shape[:2],
                sample.bbox_xyxy,
                sample.corners_tl_tr_br_bl,
            )

            _, det_conf, det_iou = evaluator.detect_plate_bbox(restored_img, gt_bbox=scaled_bbox)
            per_pipe_ious.setdefault(pipe_id, []).append(det_iou)
            per_pipe_confs.setdefault(pipe_id, []).append(det_conf)

            pred_text = evaluator.recognize_plate_text(
                restored_img,
                plate_bbox=scaled_bbox,
                corners_tl_tr_br_bl=scaled_corners,
                strip_left_ratio=strip_left_ratio,
            )

            if not eval_full_chinese and len(pred_text) > 0 and ("\u4e00" <= pred_text[0] <= "\u9fff"):
                pred_eval = pred_text[1:]
            else:
                pred_eval = pred_text

            cer, exact = levenshtein_cer(pred_eval, gt_target, allow_chinese=eval_full_chinese)

            if capture_visual:
                crop_vis, _ = evaluator.extract_plate_crop(
                    restored_img,
                    bbox_xyxy=scaled_bbox,
                    corners_tl_tr_br_bl=scaled_corners,
                    use_rectification=True,
                    strip_left_ratio=strip_left_ratio,
                )
                visual_crops[pipe_id] = (crop_vis, pred_eval, cer)

            per_pipe_records.setdefault(pipe_id, []).append({
                "PSNR": iq["PSNR"],
                "SSIM": iq["SSIM"],
                "NIQE": iq["NIQE_Proxy"],
                "CER": cer,
                "ExactAcc": exact * 100.0,
            })

        if capture_visual and visual_crops:
            vis_path = os.path.join(visual_out_dir, f"sample_{idx:02d}_{gt_target}.png")
            save_visual_diagnostic_strip(visual_crops, gt_target, vis_path)

    summary_rows = []
    for pipe_id, recs in per_pipe_records.items():
        df_p = pd.DataFrame(recs)
        ap50 = compute_ap50(per_pipe_ious[pipe_id], per_pipe_confs[pipe_id], iou_thresh=0.50) * 100.0
        ap70 = compute_ap50(per_pipe_ious[pipe_id], per_pipe_confs[pipe_id], iou_thresh=0.70) * 100.0

        row = {"Dataset": dataset_name, "Pipeline ID": pipe_id}
        if has_full_ref:
            row["PSNR (dB)"] = df_p["PSNR"].mean()
            row["SSIM"] = df_p["SSIM"].mean()
        row["NIQE"] = df_p["NIQE"].mean()
        row["mAP@50 (%)"] = ap50
        row["AP@70 (%)"] = ap70
        row["CER"] = df_p["CER"].mean()
        row["Exact Acc (%)"] = df_p["ExactAcc"].mean()
        summary_rows.append(row)

    return pd.DataFrame(summary_rows)


def export_latex_booktabs_table(df: pd.DataFrame, caption: str, label: str, out_tex_path: str):
    """Exports an ICASSP spconf.sty-ready LaTeX booktabs table, auto-hiding empty PSNR/SSIM."""
    os.makedirs(os.path.dirname(out_tex_path) or ".", exist_ok=True)
    has_ref = ("PSNR (dB)" in df.columns) and df["PSNR (dB)"].notna().any()

    if has_ref:
        col_spec = "@{}lcccccc@{}"
        header = (
            r"\textbf{Pipeline ID} & \textbf{PSNR (dB)}$\uparrow$ & \textbf{SSIM}$\uparrow$ & "
            r"\textbf{NIQE}$\downarrow$ & \textbf{mAP@50 (\%)}$\uparrow$ & \textbf{CER}$\downarrow$ & "
            r"\textbf{Exact (\%)}$\uparrow$ \\ \midrule"
        )
    else:
        col_spec = "@{}lccccc@{}"
        header = (
            r"\textbf{Pipeline ID} & \textbf{NIQE}$\downarrow$ & \textbf{mAP@50 (\%)}$\uparrow$ & "
            r"\textbf{AP@70 (\%)}$\uparrow$ & \textbf{CER}$\downarrow$ & \textbf{Exact (\%)}$\uparrow$ \\ \midrule"
        )

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        r"\vspace{0.1cm}",
        r"\resizebox{\columnwidth}{!}{%",
        f"\\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        header,
    ]

    for _, row in df.iterrows():
        if has_ref:
            lines.append(
                f"\\texttt{{{row['Pipeline ID']}}} & "
                f"{row['PSNR (dB)']:.2f} & {row['SSIM']:.3f} & {row['NIQE']:.2f} & "
                f"{row['mAP@50 (%)']:.1f} & {row['CER']:.3f} & {row['Exact Acc (%)']:.1f} \\\\"
            )
        else:
            lines.append(
                f"\\texttt{{{row['Pipeline ID']}}} & "
                f"{row['NIQE']:.2f} & {row['mAP@50 (%)']:.1f} & {row['AP@70 (%)']:.1f} & "
                f"{row['CER']:.3f} & {row['Exact Acc (%)']:.1f} \\\\"
            )
        if row["Pipeline ID"] in ("Baseline-Raw", "S1-AI-Ours", "S2-AI-Ours"):
            lines.append(r"\midrule")

    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])

    with open(out_tex_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[LaTeX Export] Saved '{out_tex_path}'.")