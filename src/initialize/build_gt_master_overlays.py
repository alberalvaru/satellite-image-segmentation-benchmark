# src/initialize/build_gt_master_overlays.py

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.utils.paths import get_data_paths
from src.utils.tif_visualizer import tif_to_png_visualizer


@dataclass
class GTMasterConfig:
    data_root: str | Path = "data"

    # Short AOI identifiers (e.g. ["germany", "louisiana_east"]).
    use_aois: list[str] | None = None

    # Optional per-AOI image limit for validation and debugging.
    max_images_per_aoi: int | None = None

    # Overwrite existing overlay images when enabled.
    overwrite: bool = False

    # Visualization parameters.
    p_low: float = 2
    p_high: float = 98
    alpha: float = 0.20
    thickness: int = 1


def build_gt_master_overlays(cfg: GTMasterConfig) -> Path:
    """
    Generate a unified set of ground-truth overlay visualizations by rendering
    normalized annotations on top of the corresponding pre-event satellite
    imagery.

    One PNG file is generated per image and stored in the gt_master directory
    to facilitate qualitative inspection, dataset validation, and benchmark
    reporting.

    Parameters
    ----------
    cfg : GTMasterConfig
        Overlay generation configuration.

    Returns
    -------
    Path
        Directory containing the generated overlay images.
    """

    paths = get_data_paths(cfg.data_root)

    index_csv = paths.master_index_csv
    if not index_csv.exists():
        raise FileNotFoundError(
            f"Master index not found: {index_csv}. "
            "Run 'python -m src.initialize.create_master_csv' first."
        )

    df = pd.read_csv(index_csv)

    # Filter the dataset using the selected AOIs.
    if cfg.use_aois:
        df = df[df["aoi_short"].isin(cfg.use_aois)].copy()

    # Directory containing normalized annotations.
    norm_root = paths.interim / "annotations_normalized"
    if not norm_root.exists():
        raise FileNotFoundError(
            f"Normalized annotation directory not found: {norm_root}. "
            "Run the annotation normalization step first."
        )

    # Directory containing all generated ground-truth overlays.
    out_dir = paths.interim / "gt_master"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 90)
    print("Generating ground-truth overlay visualizations")
    print(f"Index: {index_csv}")
    print(f"Normalized annotations: {norm_root}")
    print(f"Output directory: {out_dir}")
    print("=" * 90)

    gt_ok = 0
    skipped = 0
    missing_txt = 0
    missing_img = 0

    # Process each AOI independently so that the optional image limit
    # is applied on a per-AOI basis.
    for aoi_short, df_aoi in df.groupby("aoi_short"):
        df_aoi = df_aoi.reset_index(drop=True)

        if cfg.max_images_per_aoi is not None:
            df_aoi = df_aoi.iloc[: cfg.max_images_per_aoi]

        print(f"\n[AOI] {aoi_short} | images: {len(df_aoi)}")

        for i, row in df_aoi.iterrows():
            image_id = str(row["image_id"])
            tif_path = Path(row["image_path"])

            if not tif_path.exists():
                missing_img += 1
                skipped += 1
                continue

            # Normalized annotation file associated with the image.
            yolo_txt = norm_root / aoi_short / f"{image_id}.txt"

            if not yolo_txt.exists():
                missing_txt += 1
                skipped += 1
                continue

            # Standardized output filename.
            out_gt = out_dir / f"{aoi_short}__{image_id}_gt.png"

            if out_gt.exists() and not cfg.overwrite:
                continue

            # Generate the annotated overlay image.
            out_png = tif_to_png_visualizer(
                tif_path=tif_path,
                yolo_txt=yolo_txt,
                out_dir=out_dir,
                delete_plain_if_annotated=True,
                p_low=cfg.p_low,
                p_high=cfg.p_high,
                alpha=cfg.alpha,
                thickness=cfg.thickness,
            )

            # Standardize the filename returned by the visualization utility.
            if out_gt.exists():
                out_gt.unlink()

            out_png.rename(out_gt)

            gt_ok += 1

            if gt_ok % 50 == 0:
                print(
                    f"  [INFO] GT generated: {gt_ok} | skipped: {skipped}"
                )

    print("\n" + "=" * 90)
    print("GROUND-TRUTH OVERLAY GENERATION COMPLETED")
    print("=" * 90)
    print(f"GT generated: {gt_ok}")
    print(f"Skipped: {skipped}")
    print(f"Missing images: {missing_img}")
    print(f"Missing annotation files: {missing_txt}")
    print(f"Output directory: {out_dir}")
    print("=" * 90)

    return out_dir


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description=(
            "Generate ground-truth PNG overlays by rendering normalized "
            "annotations on top of pre-event satellite imagery."
        )
    )

    parser.add_argument(
        "--data-root",
        type=str,
        default="data",
    )

    parser.add_argument(
        "--aois",
        nargs="*",
        default=None,
        help="Short AOI identifiers (e.g. germany louisiana_east)",
    )

    parser.add_argument(
        "--max-per-aoi",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    parser.add_argument(
        "--p-low",
        type=float,
        default=2,
    )

    parser.add_argument(
        "--p-high",
        type=float,
        default=98,
    )

    parser.add_argument(
        "--alpha",
        type=float,
        default=0.20,
    )

    parser.add_argument(
        "--thickness",
        type=int,
        default=1,
    )

    args = parser.parse_args()

    cfg = GTMasterConfig(
        data_root=args.data_root,
        use_aois=args.aois,
        max_images_per_aoi=args.max_per_aoi,
        overwrite=args.overwrite,
        p_low=args.p_low,
        p_high=args.p_high,
        alpha=args.alpha,
        thickness=args.thickness,
    )

    build_gt_master_overlays(cfg)


if __name__ == "__main__":
    main()