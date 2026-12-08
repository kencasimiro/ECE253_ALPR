import os
import argparse

from dataset_ucsd import UCSDFieldDataset
from run_ccpd import build_ccpd_benchmark
from stage2_restoration import load_pretrained_swinir_real_sr_x4
from alpr_eval import ALPREvaluator
from eval_core import (
    download_yolo_plate_weights,
    evaluate_dataset_split,
    export_latex_booktabs_table,
)


def main():
    parser = argparse.ArgumentParser(description="ECE 253 UCSD Nighttime Field Dataset Evaluation")
    parser.add_argument("--ucsd_dir", type=str, default="data_ucsd", help="Folder of UCSD nighttime captures")
    parser.add_argument("--manifest", type=str, default="", help="Optional CSV/JSON annotation manifest (auto-detected if omitted)")
    parser.add_argument("--upsample_factor", type=int, default=None, choices=[1, 2, 4], help="Auto-inferred from clean/ if omitted")
    parser.add_argument("--defocus_radius", type=float, default=1.8, help="Wiener pillbox radius R")
    parser.add_argument("--ocr_engine", type=str, default="easyocr", choices=["easyocr", "paddleocr"])
    parser.add_argument("--yolo_weights", type=str, default=None, help="Path to YOLOv8 plate weights (auto-downloads if omitted)")
    parser.add_argument("--no_yolo", action="store_true", help="Disable YOLOv8 detector")
    parser.add_argument("--no_swinir", action="store_true", help="Skip pretrained SwinIR 4x and use fast fallback")
    parser.add_argument("--save_visuals", type=int, default=5, help="Number of visual crop strips to save")
    parser.add_argument("--out_dir", type=str, default="results_ucsd")
    parser.add_argument("--use_gpu", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    ds = UCSDFieldDataset(
        args.ucsd_dir,
        manifest_path=args.manifest or None,
        force_full_ref=True,
    )
    samples = [ds[i] for i in range(len(ds))]
    if not samples:
        raise RuntimeError(f"No UCSD images found in '{args.ucsd_dir}'.")

    if args.upsample_factor is None:
        s0 = samples[0]
        upsample_factor = max(1, int(round(s0.clean_rgb.shape[0] / float(s0.img_rgb.shape[0]))))
    else:
        upsample_factor = args.upsample_factor

    print(f"[UCSD Runner] Loaded {len(samples)} field captures from '{args.ucsd_dir}' (M={upsample_factor}).")

    yolo_weights = args.yolo_weights
    if yolo_weights is None and not args.no_yolo:
        downloaded = download_yolo_plate_weights("checkpoints")
        yolo_weights = downloaded if downloaded else None

    swinir_model = None
    if not args.no_swinir:
        swinir_model = load_pretrained_swinir_real_sr_x4(
            save_dir="checkpoints",
            device=None if args.use_gpu else "cpu",
        )

    benchmark = build_ccpd_benchmark(
        upsample_factor=upsample_factor,
        defocus_radius=args.defocus_radius,
        use_gpu=args.use_gpu,
        swinir_model=swinir_model,
    )
    evaluator = ALPREvaluator(
        use_gpu=args.use_gpu,
        ocr_engine=args.ocr_engine,
        lang_mode="en",
        yolo_weights=yolo_weights,
    )

    vis_dir = os.path.join(args.out_dir, "visuals") if args.save_visuals > 0 else None

    df_ucsd = evaluate_dataset_split(
        dataset_name="UCSD-Night-Field",
        samples=samples,
        benchmark=benchmark,
        evaluator=evaluator,
        eval_full_chinese=False,
        visual_out_dir=vis_dir,
        save_visual_samples=args.save_visuals,
    )
    print("\n================ UCSD NIGHTTIME DATASET RESULTS ================")
    print(df_ucsd.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    df_ucsd.to_csv(os.path.join(args.out_dir, "ucsd_results.csv"), index=False)
    export_latex_booktabs_table(
        df_ucsd,
        caption=f"Restoration and ALPR ablation results on the collected UCSD nighttime dataset ({len(samples)} images).",
        label="tab:ucsd_results",
        out_tex_path=os.path.join(args.out_dir, "ucsd_table.tex"),
    )


if __name__ == "__main__":
    main()