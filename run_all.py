import os
import argparse
import pandas as pd

from dataset_ccpd import CCPDDataset
from dataset_ucsd import UCSDFieldDataset
from run_synthetic import build_synthetic_samples, generate_proposal_figure_png
from stage2_restoration import load_pretrained_swinir_real_sr_x4
from alpr_eval import ALPREvaluator
from eval_core import (
    DualStageALPRBenchmark,
    download_zerodce_checkpoint,
    download_yolo_plate_weights,
    evaluate_dataset_split,
    export_latex_booktabs_table,
)


DEFAULT_CCPD_RADIUS = {
    "CCPD-Night": 1.2,
    "CCPD-Distance": 1.2,
    "CCPD-Blur": 1.4,
}


def export_master_combined_latex(df_all: pd.DataFrame, out_tex_path: str):
    """Exports a macro-averaged LaTeX table across all evaluated datasets."""
    metric_cols = [
        c for c in ["PSNR (dB)", "SSIM", "NIQE", "mAP@50 (%)", "AP@70 (%)", "CER", "Exact Acc (%)"]
        if c in df_all.columns
    ]
    avg_df = df_all.groupby("Pipeline ID", sort=False)[metric_cols].mean().reset_index()
    export_latex_booktabs_table(
        avg_df,
        caption="Macro-averaged restoration and ALPR metrics across Synthetic, CCPD, and UCSD datasets.",
        label="tab:macro_summary",
        out_tex_path=out_tex_path,
    )
    return avg_df


def main():
    parser = argparse.ArgumentParser(description="ECE 253 Master Runner (Synthetic + CCPD + UCSD)")
    parser.add_argument("--ccpd_root", type=str, default="dataset_ccpd", help="Folder containing ccpd_db, ccpd_blur, ccpd_fn")
    parser.add_argument("--ucsd_dir", type=str, default="data_ucsd", help="Folder of UCSD nighttime field images")
    parser.add_argument("--ucsd_manifest", type=str, default="", help="Optional CSV/JSON manifest inside ucsd_dir")
    parser.add_argument("--synth_plates", type=int, default=10, help="Clean synthetic plates x 9 (sigma, R) pairs (22 -> 198 images)")
    parser.add_argument("--ccpd_max_samples", type=int, default=100, help="Max images per CCPD subset")
    parser.add_argument("--max_night_brightness", type=float, default=55.0, help="Brightness filter for ccpd_db")
    parser.add_argument("--decimation", type=int, default=2, choices=[1, 2, 4])
    parser.add_argument("--ocr_engine", type=str, default="easyocr", choices=["easyocr", "paddleocr"])
    parser.add_argument("--eval_full_chinese", action="store_true", help="Score Chinese province char on CCPD")
    parser.add_argument("--no_swinir", action="store_true", help="Use fast Stage 2 fallback instead of SwinIR 4x")
    parser.add_argument("--no_yolo", action="store_true", help="Disable YOLOv8 plate detector")
    parser.add_argument("--save_visuals", type=int, default=3, help="Visual crop strips saved per dataset")
    parser.add_argument("--out_dir", type=str, default="results_all")
    parser.add_argument("--use_gpu", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = None if args.use_gpu else "cpu"

    zerodce_ckpt = download_zerodce_checkpoint("checkpoints") or None
    yolo_weights = None if args.no_yolo else (download_yolo_plate_weights("checkpoints") or None)
    swinir_model = None if args.no_swinir else load_pretrained_swinir_real_sr_x4("checkpoints", device=device)

    eval_en = ALPREvaluator(use_gpu=args.use_gpu, ocr_engine=args.ocr_engine, lang_mode="en", yolo_weights=yolo_weights)
    eval_ccpd = (
        ALPREvaluator(use_gpu=args.use_gpu, ocr_engine=args.ocr_engine, lang_mode="ch", yolo_weights=yolo_weights)
        if args.eval_full_chinese
        else eval_en
    )

    all_dfs = []

    # 1. Controlled Synthetic Benchmark
    synth_bench = DualStageALPRBenchmark(
        upsample_factor=max(2, args.decimation),
        defocus_radius=3.0,
        zerodce_ckpt=zerodce_ckpt,
        swinir_model=swinir_model,
        device=device,
    )
    generate_proposal_figure_png(synth_bench, out_path="proposal_figure.png")

    synth_samples = build_synthetic_samples(
        num_plates=args.synth_plates,
        sigma_list=(15.0, 30.0, 50.0),
        radius_list=(2.0, 4.0, 6.0),
        decimation_factor=max(2, args.decimation),
    )
    print(f"\n[RUN ALL 1/3] Controlled Synthetic Benchmark ({len(synth_samples)} images)...")
    df_synth = evaluate_dataset_split(
        dataset_name="Synthetic-Benchmark",
        samples=synth_samples,
        benchmark=synth_bench,
        evaluator=eval_en,
        eval_full_chinese=False,
        visual_out_dir=os.path.join(args.out_dir, "visuals", "synthetic") if args.save_visuals > 0 else None,
        save_visual_samples=args.save_visuals,
    )
    all_dfs.append(df_synth)
    print("\n================ SYNTHETIC BENCHMARK RESULTS ================")
    print(df_synth.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    df_synth.to_csv(os.path.join(args.out_dir, "synthetic_results.csv"), index=False)
    export_latex_booktabs_table(
        df_synth,
        caption=f"Full-reference restoration and OCR ablation on the Controlled Synthetic Benchmark ({len(synth_samples)} images).",
        label="tab:synthetic_results",
        out_tex_path=os.path.join(args.out_dir, "synthetic_table.tex"),
    )

    # 2. CCPD Subsets
    ccpd_map = {
        "CCPD-Night": os.path.join(args.ccpd_root, "ccpd_db"),
        "CCPD-Blur": os.path.join(args.ccpd_root, "ccpd_blur"),
        "CCPD-Distance": os.path.join(args.ccpd_root, "ccpd_fn"),
    }
    active_ccpd = {k: v for k, v in ccpd_map.items() if os.path.isdir(v)}
    upsample_ccpd = args.decimation if args.decimation > 1 else 2

    if not active_ccpd:
        print(f"\n[RUN ALL 2/3] Skipping CCPD (no ccpd_db/ccpd_blur/ccpd_fn found inside '{args.ccpd_root}').")
    else:
        for subset_name, subset_path in active_ccpd.items():
            radius = DEFAULT_CCPD_RADIUS.get(subset_name, 1.2)
            ccpd_bench = DualStageALPRBenchmark(
                upsample_factor=upsample_ccpd,
                defocus_radius=radius,
                zerodce_ckpt=zerodce_ckpt,
                swinir_model=swinir_model,
                device=device,
            )
            max_bright = args.max_night_brightness if (subset_name == "CCPD-Night" and args.max_night_brightness < 255) else None
            ds = CCPDDataset(
                subset_dir=subset_path,
                subset_name=subset_name,
                max_samples=args.ccpd_max_samples,
                decimation_factor=args.decimation,
                max_brightness=max_bright,
                use_orig_as_ref=True,
            )
            samples = [ds[i] for i in range(len(ds))]
            print(f"\n[RUN ALL 2/3] {subset_name} ({len(samples)} images, R={radius})...")
            slug = subset_name.lower().replace("-", "_")
            df_c = evaluate_dataset_split(
                dataset_name=subset_name,
                samples=samples,
                benchmark=ccpd_bench,
                evaluator=eval_ccpd,
                eval_full_chinese=args.eval_full_chinese,
                visual_out_dir=os.path.join(args.out_dir, "visuals", slug) if args.save_visuals > 0 else None,
                save_visual_samples=args.save_visuals,
            )
            all_dfs.append(df_c)
            print(f"\n================ {subset_name.upper()} RESULTS ================")
            print(df_c.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
            df_c.to_csv(os.path.join(args.out_dir, f"{slug}_results.csv"), index=False)
            export_latex_booktabs_table(
                df_c,
                caption=f"Restoration and ALPR ablation on {subset_name} ({len(samples)} images).",
                label=f"tab:{slug}_results",
                out_tex_path=os.path.join(args.out_dir, f"{slug}_table.tex"),
            )

    # 3. UCSD Nighttime Field Dataset
    if os.path.isdir(args.ucsd_dir):
        ds_ucsd = UCSDFieldDataset(
            args.ucsd_dir,
            manifest_path=args.ucsd_manifest or None,
            force_full_ref=False,
        )
        ucsd_samples = [ds_ucsd[i] for i in range(len(ds_ucsd))]
        if ucsd_samples:
            s0 = ucsd_samples[0]
            inferred_m = (
                max(1, int(round(s0.clean_rgb.shape[0] / float(s0.img_rgb.shape[0]))))
                if s0.clean_rgb is not None
                else 1
            )
            ucsd_bench = DualStageALPRBenchmark(
                upsample_factor=inferred_m,
                defocus_radius=1.8,
                zerodce_ckpt=zerodce_ckpt,
                swinir_model=swinir_model,
                device=device,
            )
            print(f"\n[RUN ALL 3/3] UCSD Nighttime Field Dataset ({len(ucsd_samples)} images, M={inferred_m})...")
            df_u = evaluate_dataset_split(
                dataset_name="UCSD-Night-Field",
                samples=ucsd_samples,
                benchmark=ucsd_bench,
                evaluator=eval_en,
                eval_full_chinese=False,
                visual_out_dir=os.path.join(args.out_dir, "visuals", "ucsd") if args.save_visuals > 0 else None,
                save_visual_samples=args.save_visuals,
            )
            all_dfs.append(df_u)
            print("\n================ UCSD NIGHTTIME DATASET RESULTS ================")
            print(df_u.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
            df_u.to_csv(os.path.join(args.out_dir, "ucsd_results.csv"), index=False)
            export_latex_booktabs_table(
                df_u,
                caption=f"Restoration and ALPR ablation on the collected UCSD nighttime dataset ({len(ucsd_samples)} images).",
                label="tab:ucsd_results",
                out_tex_path=os.path.join(args.out_dir, "ucsd_table.tex"),
            )
    else:
        print(f"\n[RUN ALL 3/3] Skipping UCSD ('{args.ucsd_dir}' not found).")

    # 4. Combined Master Export
    if all_dfs:
        df_all = pd.concat(all_dfs, ignore_index=True)
        df_all.to_csv(os.path.join(args.out_dir, "all_datasets_summary.csv"), index=False)
        macro_df = export_master_combined_latex(
            df_all,
            out_tex_path=os.path.join(args.out_dir, "all_datasets_table.tex"),
        )
        print("\n================ MACRO-AVERAGED SUMMARY (ALL DATASETS) ================")
        print(macro_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        print(f"\n[Done] All CSVs, LaTeX tables, visual strips, and proposal_figure.png saved to '{args.out_dir}/'.")


if __name__ == "__main__":
    main()