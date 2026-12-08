import os
import argparse
import cv2
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple

from dataset_common import PlateSample
from degradation import forward_degradation_model, generate_synthetic_california_plate
from stage2_restoration import load_pretrained_swinir_real_sr_x4
from alpr_eval import ALPREvaluator
from eval_core import (
    DualStageALPRBenchmark,
    download_zerodce_checkpoint,
    download_yolo_plate_weights,
    evaluate_dataset_split,
    export_latex_booktabs_table,
)


def build_synthetic_samples(
    num_plates: int = 10,
    sigma_list: Tuple[float, ...] = (15.0, 30.0, 50.0),
    radius_list: Tuple[float, ...] = (2.0, 4.0, 6.0),
    decimation_factor: int = 2,
    seed: int = 253,
) -> List[PlateSample]:
    rng = np.random.default_rng(seed)
    alphabet = list("ABCDEFGHJKLMNPQRSTUVWXYZ")
    digits = list("0123456789")

    samples: List[PlateSample] = []
    idx = 0
    for _ in range(num_plates):
        plate_text = (
            f"{rng.choice(digits)}"
            f"{''.join(rng.choice(alphabet, 3))}"
            f"{''.join(rng.choice(digits, 3))}"
        )
        clean_rgb, bbox = generate_synthetic_california_plate(plate_text=plate_text)
        H, W = clean_rgb.shape[:2]

        for sigma in sigma_list:
            for R in radius_list:
                deg_rgb, meta = forward_degradation_model(
                    clean_rgb,
                    gamma=2.1,
                    defocus_radius=R,
                    decimation_factor=decimation_factor,
                    shot_noise_alpha=55.0,
                    read_noise_sigma=sigma,
                    add_headlight_glare=True,
                    seed=1000 + idx,
                )
                samples.append(
                    PlateSample(
                        image_id=f"synth_{plate_text}_s{int(sigma)}_R{int(R)}_M{decimation_factor}",
                        img_rgb=deg_rgb,
                        orig_shape=(H, W),
                        clean_rgb=clean_rgb,
                        gt_text_full=plate_text,
                        gt_text_alnum=plate_text,
                        bbox_xyxy=bbox,
                        corners_tl_tr_br_bl=None,
                        metadata=meta,
                    )
                )
                idx += 1
    return samples


def generate_proposal_figure_png(benchmark: DualStageALPRBenchmark, out_path: str = "proposal_figure.png"):
    """Generates the 5-panel Figure 2 image automatically loaded by main.tex."""
    clean_rgb, _ = generate_synthetic_california_plate("8XJM924")
    H, W = clean_rgb.shape[:2]

    s1_deg, _ = forward_degradation_model(
        clean_rgb, gamma=2.1, defocus_radius=0.5, decimation_factor=1,
        shot_noise_alpha=45.0, read_noise_sigma=32.0, add_headlight_glare=True, seed=10,
    )
    s2_deg, _ = forward_degradation_model(
        clean_rgb, gamma=1.0, defocus_radius=3.0, decimation_factor=2,
        shot_noise_alpha=0.0, read_noise_sigma=1.0, add_headlight_glare=False, seed=20,
    )
    s2_vis = cv2.resize(s2_deg, (W, H), interpolation=cv2.INTER_NEAREST)

    comb_deg, _ = forward_degradation_model(
        clean_rgb, gamma=2.0, defocus_radius=3.0, decimation_factor=2,
        shot_noise_alpha=50.0, read_noise_sigma=25.0, add_headlight_glare=True, seed=30,
    )
    comb_vis = cv2.resize(comb_deg, (W, H), interpolation=cv2.INTER_NEAREST)
    restored_vis = benchmark.run_all_pipelines(comb_deg)["Cascade-A"]

    panels = [
        ("(a) Clean Reference", clean_rgb),
        ("(b) Stage 1: High-ISO Noise", s1_deg),
        ("(c) Stage 2: Defocus + 2x LR", s2_vis),
        ("(d) Combined Artifacts", comb_vis),
        ("(e) Restored (Cascade-A)", restored_vis),
    ]

    fig, axes = plt.subplots(1, 5, figsize=(15, 2.4))
    for ax, (title, img) in zip(axes, panels):
        ax.imshow(img)
        ax.set_xlabel(title, fontsize=9.5, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Figure Export] Saved '{out_path}'.")


def main():
    parser = argparse.ArgumentParser(description="ECE 253 Controlled Synthetic Benchmark (Full-Reference PSNR/SSIM)")
    parser.add_argument("--num_plates", type=int, default=6, help="Clean plates x 9 (sigma, R) pairs (22 -> 198 images)")
    parser.add_argument("--decimation", type=int, default=2, choices=[2, 4])
    parser.add_argument("--defocus_radius", type=float, default=3.0, help="Wiener PSF radius R")
    parser.add_argument("--ocr_engine", type=str, default="easyocr", choices=["easyocr", "paddleocr"])
    parser.add_argument("--no_swinir", action="store_true")
    parser.add_argument("--no_yolo", action="store_true")
    parser.add_argument("--save_visuals", type=int, default=3)
    parser.add_argument("--out_dir", type=str, default="results_synthetic")
    parser.add_argument("--use_gpu", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    ckpt_path = download_zerodce_checkpoint("checkpoints")
    yolo_weights = None if args.no_yolo else (download_yolo_plate_weights("checkpoints") or None)
    swinir_model = None if args.no_swinir else load_pretrained_swinir_real_sr_x4(
        save_dir="checkpoints", device=None if args.use_gpu else "cpu"
    )

    benchmark = DualStageALPRBenchmark(
        upsample_factor=args.decimation,
        defocus_radius=args.defocus_radius,
        zerodce_ckpt=ckpt_path if ckpt_path else None,
        swinir_model=swinir_model,
        device=None if args.use_gpu else "cpu",
    )
    evaluator = ALPREvaluator(
        use_gpu=args.use_gpu,
        ocr_engine=args.ocr_engine,
        lang_mode="en",
        yolo_weights=yolo_weights,
    )

    generate_proposal_figure_png(benchmark, out_path="proposal_figure.png")

    samples = build_synthetic_samples(
        num_plates=args.num_plates,
        sigma_list=(15.0, 30.0, 50.0),
        radius_list=(2.0, 4.0, 6.0),
        decimation_factor=args.decimation,
    )
    print(f"[Synthetic Runner] Evaluating {len(samples)} synthetic degraded plates...")

    df_synth = evaluate_dataset_split(
        dataset_name="Synthetic-Benchmark",
        samples=samples,
        benchmark=benchmark,
        evaluator=evaluator,
        eval_full_chinese=False,
        visual_out_dir=os.path.join(args.out_dir, "visuals") if args.save_visuals > 0 else None,
        save_visual_samples=args.save_visuals,
    )

    print("\n================ CONTROLLED SYNTHETIC BENCHMARK ================")
    print(df_synth.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    df_synth.to_csv(os.path.join(args.out_dir, "synthetic_results.csv"), index=False)
    export_latex_booktabs_table(
        df_synth,
        caption=f"Full-reference restoration and OCR ablation on the Controlled Synthetic Benchmark ({len(samples)} images).",
        label="tab:synthetic_results",
        out_tex_path=os.path.join(args.out_dir, "synthetic_table.tex"),
    )


if __name__ == "__main__":
    main()