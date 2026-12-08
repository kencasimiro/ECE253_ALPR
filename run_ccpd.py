import os
import argparse
import pandas as pd

from dataset_ccpd import CCPDDataset
from alpr_eval import ALPREvaluator
from stage2_restoration import load_pretrained_swinir_real_sr_x4
from eval_core import (
    DualStageALPRBenchmark,
    download_zerodce_checkpoint,
    download_yolo_plate_weights,
    evaluate_dataset_split,
    export_latex_booktabs_table,
)


DEFAULT_SUBSET_RADIUS = {
    "CCPD-Night": 1.2,
    "CCPD-Distance": 1.2,
    "CCPD-Blur": 1.4,
}


def build_ccpd_benchmark(
    upsample_factor: int,
    defocus_radius: float,
    use_gpu: bool = True,
    swinir_model=None,
) -> DualStageALPRBenchmark:
    ckpt_path = download_zerodce_checkpoint("checkpoints")
    device = None if use_gpu else "cpu"
    return DualStageALPRBenchmark(
        upsample_factor=upsample_factor,
        defocus_radius=defocus_radius,
        zerodce_ckpt=ckpt_path if ckpt_path else None,
        swinir_model=swinir_model,
        device=device,
    )


def main():
    parser = argparse.ArgumentParser(description="ECE 253 CCPD-Only Nighttime ALPR Evaluation")
    parser.add_argument("--ccpd_root", type=str, default="", help="Root CCPD folder containing ccpd_db, ccpd_blur, ccpd_fn")
    parser.add_argument("--ccpd_night_dir", type=str, default="", help="Optional explicit path to ccpd_db (Night)")
    parser.add_argument("--ccpd_blur_dir", type=str, default="", help="Optional explicit path to ccpd_blur")
    parser.add_argument("--ccpd_fn_dir", type=str, default="", help="Optional explicit path to ccpd_fn (Distance)")
    parser.add_argument("--max_samples", type=int, default=500, help="Max images per CCPD subset")
    parser.add_argument("--max_night_brightness", type=float, default=55.0, help="Max CCPD brightness score for ccpd_db (set 255 to disable)")
    parser.add_argument("--decimation", type=int, default=2, choices=[1, 2, 4], help="Downsampling factor M applied to CCPD")
    parser.add_argument("--defocus_radius", type=float, default=None, help="Override Wiener pillbox radius R")
    parser.add_argument("--ocr_engine", type=str, default="easyocr", choices=["easyocr", "paddleocr"])
    parser.add_argument("--eval_full_chinese", action="store_true", help="Include Chinese province char in CER")
    parser.add_argument("--yolo_weights", type=str, default=None, help="Path to YOLOv8 plate detector weights")
    parser.add_argument("--no_yolo", action="store_true", help="Skip YOLOv8 auto-download")
    parser.add_argument("--no_swinir", action="store_true", help="Skip pretrained SwinIR 4x download and use fast fallback")
    parser.add_argument("--save_visuals", type=int, default=3, help="Number of visual diagnostic strips to save per subset")
    parser.add_argument("--out_dir", type=str, default="results_ccpd", help="Output folder for CSV, visuals, and LaTeX tables")
    parser.add_argument("--use_gpu", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    subset_map = {
        "CCPD-Night": args.ccpd_night_dir or (os.path.join(args.ccpd_root, "ccpd_db") if args.ccpd_root else ""),
        "CCPD-Blur": args.ccpd_blur_dir or (os.path.join(args.ccpd_root, "ccpd_blur") if args.ccpd_root else ""),
        "CCPD-Distance": args.ccpd_fn_dir or (os.path.join(args.ccpd_root, "ccpd_fn") if args.ccpd_root else ""),
    }
    active_subsets = {k: v for k, v in subset_map.items() if v and os.path.isdir(v)}

    if not active_subsets:
        raise FileNotFoundError(
            "No valid CCPD subset directories found. Pass --ccpd_root /path/to/dataset_ccpd "
            "or specify --ccpd_night_dir / --ccpd_blur_dir / --ccpd_fn_dir."
        )

    # Load YOLOv8 plate detector
    yolo_weights = args.yolo_weights
    if yolo_weights is None and not args.no_yolo:
        downloaded = download_yolo_plate_weights("checkpoints")
        yolo_weights = downloaded if downloaded else None

    # Load pretrained SwinIR real_sr 4x once across all subsets
    swinir_model = None
    if not args.no_swinir:
        swinir_model = load_pretrained_swinir_real_sr_x4(
            save_dir="checkpoints",
            device=None if args.use_gpu else "cpu",
        )

    upsample_factor = args.decimation if args.decimation > 1 else 2
    evaluator = ALPREvaluator(
        use_gpu=args.use_gpu,
        ocr_engine=args.ocr_engine,
        lang_mode="ch" if args.eval_full_chinese else "en",
        yolo_weights=yolo_weights,
    )

    all_tables = []
    for subset_name, subset_path in active_subsets.items():
        radius = args.defocus_radius if args.defocus_radius is not None else DEFAULT_SUBSET_RADIUS.get(subset_name, 1.2)
        benchmark = build_ccpd_benchmark(
            upsample_factor=upsample_factor,
            defocus_radius=radius,
            use_gpu=args.use_gpu,
            swinir_model=swinir_model,
        )

        max_bright = args.max_night_brightness if (subset_name == "CCPD-Night" and args.max_night_brightness < 255) else None
        ds = CCPDDataset(
            subset_dir=subset_path,
            subset_name=subset_name,
            max_samples=args.max_samples,
            decimation_factor=args.decimation,
            max_brightness=max_bright,
        )
        print(f"\n[CCPD Runner] Evaluating {subset_name} ({len(ds)} images, R={radius}) from {subset_path}...")
        samples = [ds[i] for i in range(len(ds))]

        slug = subset_name.lower().replace("-", "_")
        vis_dir = os.path.join(args.out_dir, "visuals", slug) if args.save_visuals > 0 else None

        df_res = evaluate_dataset_split(
            dataset_name=subset_name,
            samples=samples,
            benchmark=benchmark,
            evaluator=evaluator,
            eval_full_chinese=args.eval_full_chinese,
            visual_out_dir=vis_dir,
            save_visual_samples=args.save_visuals,
        )
        all_tables.append(df_res)

        print(f"\n================ {subset_name.upper()} RESULTS ================")
        print(df_res.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

        df_res.to_csv(os.path.join(args.out_dir, f"{slug}_results.csv"), index=False)
        export_latex_booktabs_table(
            df_res,
            caption=f"Restoration and ALPR ablation results on {subset_name} ({len(ds)} images).",
            label=f"tab:{slug}_results",
            out_tex_path=os.path.join(args.out_dir, f"{slug}_table.tex"),
        )

    combined_df = pd.concat(all_tables, ignore_index=True)
    combined_df.to_csv(os.path.join(args.out_dir, "ccpd_all_subsets.csv"), index=False)
    print(f"\n[Done] All CCPD CSV, visual strips, and LaTeX outputs saved under '{args.out_dir}/'.")


if __name__ == "__main__":
    main()