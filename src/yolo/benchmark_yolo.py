from __future__ import annotations

import argparse
import random
import re
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from src.yolo.build_dataset import build_yolo_dataset
from src.yolo.qc import generate_yolo_qc
from src.utils.paths import get_data_paths

try:
    import yaml
except Exception:
    yaml = None


# -----------------------------------------------------------------------------
# Config helpers
# -----------------------------------------------------------------------------

def _parse_resolution_from_run_name(run_name: str) -> int | None:
    """
    Extract resolution from names like:
      instseg_yolo_res640_noaug
      instseg_yolo_res768_noaug
      instseg_yolo_res1024_noaug
    """
    match = re.search(r"res(\d+)", run_name.lower())
    if match is None:
        return None
    return int(match.group(1))


def _load_yaml(path: Path) -> dict:
    """Read a YAML file and return a dictionary."""
    if yaml is None:
        raise RuntimeError("PyYAML is required to read args.yaml")

    if not path.exists():
        raise FileNotFoundError(f"YAML file not found: {path}")

    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if data is None:
        data = {}

    if not isinstance(data, dict):
        raise RuntimeError(f"YAML content is not a dictionary: {path}")

    return data


def _dict_keys_to_int_if_possible(d: dict) -> dict:
    """Convert keys like '0', '1' to integers when possible."""
    out = {}
    for key, value in d.items():
        try:
            new_key = int(key)
        except Exception:
            new_key = key
        out[new_key] = value
    return out


def _to_namespace(d: dict) -> SimpleNamespace:
    """Convert a dictionary to an object with attributes."""
    return SimpleNamespace(**d)


def _normalise_yolo_cfg_dict(
    cfg_dict: dict,
    *,
    run_dir: Path,
    default_data_root: str,
    default_use_aois: list[str],
    default_val_ratio: float,
    default_image_copy_format: str,
    default_conf_thres: float,
    default_include_classes: list[int],
    default_class_names: dict[int, str],
) -> dict:
    """
    Convert Ultralytics args.yaml into the cfg object expected by this project.

    args.yaml is not the original project config. It is the configuration saved
    by Ultralytics. Therefore, project-specific fields are reconstructed here.
    """
    cfg = dict(cfg_dict)

    run_name = run_dir.name
    res_from_name = _parse_resolution_from_run_name(run_name)

    # Project/run identity
    cfg.setdefault("run_name", run_name)
    cfg.setdefault("name", run_name)
    cfg.setdefault("yolo_build_name", run_name)
    cfg.setdefault("runs_dir", "runs")

    # Base paths
    cfg.setdefault("data_root", default_data_root)

    # Dataset split and materialization
    cfg.setdefault("seed", 0)
    cfg.setdefault("val_ratio", default_val_ratio)
    cfg.setdefault("use_aois", default_use_aois)
    cfg.setdefault("image_copy_format", default_image_copy_format)

    # Project classes. Original normalized YOLO labels:
    #   0 = building
    #   1 = road
    cfg.setdefault("include_classes", default_include_classes)
    cfg.setdefault("class_names", default_class_names)
    cfg.setdefault("names", default_class_names)
    cfg.setdefault("num_classes", len(cfg["include_classes"]))

    # Inference/QC parameters
    cfg.setdefault("conf_thres", default_conf_thres)
    cfg.setdefault("min_points_per_instance", 3)

    # Resolution aliases used by different modules
    if "imgsz" not in cfg and res_from_name is not None:
        cfg["imgsz"] = res_from_name

    resolution = cfg.get("imgsz", res_from_name)
    cfg.setdefault("image_size", resolution)
    cfg.setdefault("img_size", resolution)
    cfg.setdefault("final_size", resolution)
    cfg.setdefault("resize_size", resolution)
    cfg.setdefault("tile_size", resolution)

    # Type normalization
    cfg["run_name"] = str(cfg["run_name"])
    cfg["name"] = str(cfg["name"])
    cfg["yolo_build_name"] = str(cfg["yolo_build_name"])
    cfg["data_root"] = str(cfg["data_root"])
    cfg["image_copy_format"] = str(cfg["image_copy_format"])

    if isinstance(cfg["use_aois"], str):
        cfg["use_aois"] = [cfg["use_aois"]]
    cfg["use_aois"] = [str(x) for x in cfg["use_aois"]]

    cfg["seed"] = int(cfg["seed"])
    cfg["val_ratio"] = float(cfg["val_ratio"])
    cfg["conf_thres"] = float(cfg["conf_thres"])
    cfg["min_points_per_instance"] = int(cfg["min_points_per_instance"])
    cfg["include_classes"] = [int(x) for x in cfg["include_classes"]]
    cfg["num_classes"] = int(cfg["num_classes"])

    if isinstance(cfg["class_names"], dict):
        cfg["class_names"] = _dict_keys_to_int_if_possible(cfg["class_names"])

    if isinstance(cfg["names"], dict):
        cfg["names"] = _dict_keys_to_int_if_possible(cfg["names"])

    for key in [
        "imgsz",
        "image_size",
        "img_size",
        "final_size",
        "resize_size",
        "tile_size",
    ]:
        if key in cfg and cfg[key] is not None:
            try:
                cfg[key] = int(cfg[key])
            except Exception:
                pass

    return cfg


def _load_cfg_from_run_dir(
    run_dir: Path,
    *,
    default_data_root: str,
    default_use_aois: list[str],
    default_val_ratio: float,
    default_image_copy_format: str,
    default_conf_thres: float,
    default_include_classes: list[int],
    default_class_names: dict[int, str],
) -> SimpleNamespace:
    """Load args.yaml and adapt it to the project cfg expected by the pipeline."""
    args_yaml = run_dir / "args.yaml"
    raw_cfg = _load_yaml(args_yaml)

    cfg_dict = _normalise_yolo_cfg_dict(
        raw_cfg,
        run_dir=run_dir,
        default_data_root=default_data_root,
        default_use_aois=default_use_aois,
        default_val_ratio=default_val_ratio,
        default_image_copy_format=default_image_copy_format,
        default_conf_thres=default_conf_thres,
        default_include_classes=default_include_classes,
        default_class_names=default_class_names,
    )

    print(f"[OK] cfg YOLO cargada desde: {args_yaml}")
    print(
        f"[INFO] run={run_dir.name} | "
        f"yolo_build_name={cfg_dict.get('yolo_build_name')} | "
        f"imgsz={cfg_dict.get('imgsz')} | "
        f"use_aois={cfg_dict.get('use_aois')} | "
        f"val_ratio={cfg_dict.get('val_ratio')} | "
        f"include_classes={cfg_dict.get('include_classes')} | "
        f"class_names={cfg_dict.get('class_names')}"
    )

    return _to_namespace(cfg_dict)


# -----------------------------------------------------------------------------
# Validation samples reconstruction
# -----------------------------------------------------------------------------

def _build_val_samples_from_yolo_dataset(yolo_dst: Path, cfg) -> list[dict]:
    """
    Reconstruct val_samples following the same split logic used by
    build_yolo_dataset.py, while preserving original metadata.
    """
    paths = get_data_paths(getattr(cfg, "data_root", "data"))
    index_csv = paths.master_index_csv
    norm_root = paths.interim / "annotations_normalized"

    if not index_csv.exists():
        raise FileNotFoundError(f" master_index_csv does not exist: {index_csv}")

    if not norm_root.exists():
        raise FileNotFoundError(f"annotations_normalized does not exist: {norm_root}")

    df = pd.read_csv(index_csv)
    df = df[df["aoi_short"].isin(cfg.use_aois)].copy()

    if df.empty:
        raise RuntimeError(f"No rows found for use_aois={cfg.use_aois}")

    df = df.sort_values(["aoi_short", "image_id"]).reset_index(drop=True)

    samples = []
    for _, row in df.iterrows():
        aoi_short = str(row["aoi_short"])
        image_id = str(row["image_id"])
        tif_path = Path(row["image_path"])
        lbl_path = norm_root / aoi_short / f"{image_id}.txt"

        if not tif_path.exists():
            continue
        if not lbl_path.exists():
            continue

        samples.append(
            {
                "source_image_path": tif_path,
                "source_label_path": lbl_path,
                "aoi_short": aoi_short,
                "source_image_id": image_id,
            }
        )

    if len(samples) == 0:
        raise RuntimeError("No valid samples found when reconstructing the YOLO split")

    rng = random.Random(cfg.seed)
    rng.shuffle(samples)

    n_val = int(len(samples) * cfg.val_ratio)
    val_samples_raw = samples[:n_val]

    out = []
    for coco_image_id, sample in enumerate(val_samples_raw, start=1):
        src_img = Path(sample["source_image_path"])
        aoi_short = str(sample["aoi_short"])
        source_image_id = str(sample["source_image_id"])

        if str(cfg.image_copy_format).lower() == "png":
            img_name = f"{src_img.stem}.png"
            lbl_name = f"{src_img.stem}.txt"
        else:
            img_name = src_img.name
            lbl_name = f"{src_img.stem}.txt"

        img_path = yolo_dst / "images" / "val" / img_name
        lbl_path = yolo_dst / "labels" / "val" / lbl_name

        if not img_path.exists():
            raise FileNotFoundError(f"Derived image does not exist: {img_path}")

        if not lbl_path.exists():
            raise FileNotFoundError(f"Derived label does not exist: {lbl_path}")

        out.append(
            {
                "image_path": img_path,
                "label_path": lbl_path,
                "image_id": coco_image_id,
                "source_image_id": source_image_id,
                "aoi_short": aoi_short,
                "source_image_path": src_img,
            }
        )

    if len(out) == 0:
        raise RuntimeError("val_samples reconstructed is empty")

    return out


# -----------------------------------------------------------------------------
# Latency summary
# -----------------------------------------------------------------------------

def _summarise_latency_csv(
    latency_csv: Path,
    *,
    discard_first: int,
    keep_last: int,
    run_name: str,
) -> dict:
    """
    Read latency_per_sample.csv, discard the first measurements and summarize
    the last keep_last measurements.
    """
    if not latency_csv.exists():
        raise FileNotFoundError(f"Latency CSV does not exist: {latency_csv}")

    df = pd.read_csv(latency_csv)

    if "sample_order" not in df.columns:
        raise RuntimeError(f"CSV does not have sample_order column: {latency_csv}")

    if "inference_ms" not in df.columns:
        raise RuntimeError(f"CSV does not have inference_ms column: {latency_csv}")

    sample_order_num = pd.to_numeric(df["sample_order"], errors="coerce")
    df_samples = df.loc[sample_order_num.notna()].copy()
    df_samples["sample_order"] = sample_order_num.loc[sample_order_num.notna()].astype(int).values
    df_samples = df_samples.sort_values("sample_order").reset_index(drop=True)

    if len(df_samples) == 0:
        raise RuntimeError(f"CSV does not have numeric latency rows: {latency_csv}")

    df_kept = df_samples.iloc[discard_first:].copy()

    if keep_last is not None and keep_last > 0:
        df_kept = df_kept.tail(keep_last).copy()

    kept_csv = latency_csv.parent / "latency_kept_last10.csv"
    df_kept.to_csv(kept_csv, index=False, encoding="utf-8")

    inference_mean = float(df_kept["inference_ms"].mean()) if len(df_kept) else float("nan")
    inference_std = float(df_kept["inference_ms"].std(ddof=1)) if len(df_kept) > 1 else float("nan")

    preprocess_mean = float("nan")
    if "preprocess_ms" in df_kept.columns and len(df_kept):
        preprocess_mean = float(df_kept["preprocess_ms"].mean())

    postprocess_mean = float("nan")
    if "postprocess_ms" in df_kept.columns and len(df_kept):
        postprocess_mean = float(df_kept["postprocess_ms"].mean())

    return {
        "run_name": run_name,
        "latency_csv": str(latency_csv),
        "kept_csv": str(kept_csv),
        "n_total_samples": int(len(df_samples)),
        "discard_first": int(discard_first),
        "n_kept": int(len(df_kept)),
        "inference_ms_mean_kept": inference_mean,
        "inference_ms_std_kept": inference_std,
        "preprocess_ms_mean_kept": preprocess_mean,
        "postprocess_ms_mean_kept": postprocess_mean,
    }


# -----------------------------------------------------------------------------
# Main benchmark
# -----------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Latency benchmark for YOLO instance segmentation over noaug runs"
    )

    parser.add_argument(
        "--runs-root",
        type=str,
        default=r"C:\Users\alber\Documents\TFM\runs\segment",
        help="Root directory where the YOLO runs are located",
    )

    parser.add_argument(
        "--run-names",
        nargs="+",
        default=[
            "instseg_yolo_res640_noaug",
            "instseg_yolo_res768_noaug",
            "instseg_yolo_res1024_noaug",
        ],
        help="Runs YOLO a benchmarkear",
    )

    parser.add_argument(
        "--n-samples",
        type=int,
        default=15,
        help="Total number of samples to evaluate per run",
    )

    parser.add_argument(
        "--discard-first",
        type=int,
        default=5,
        help="Number of first measurements to discard in the summary",
    )

    parser.add_argument(
        "--keep-last",
        type=int,
        default=10,
        help="Number of final measurements used in the summary",
    )

    parser.add_argument(
        "--out-name",
        type=str,
        default="latency_benchmark_15",
        help="Name of the output directory within each run",
    )

    parser.add_argument(
        "--data-root",
        type=str,
        default="data",
        help="Root directory for the dataset",
    )

    parser.add_argument(
        "--use-aois",
        nargs="+",
        default=["germany", "louisiana_east"],
        help="AOIs to use if args.yaml does not contain them",
    )

    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.2,
        help="Validation ratio if args.yaml does not contain it",
    )

    parser.add_argument(
        "--image-copy-format",
        type=str,
        default="png",
        help="Format of the derived YOLO images if args.yaml does not contain it",
    )

    parser.add_argument(
        "--conf-thres",
        type=float,
        default=0.25,
        help="Confidence Threshold for QC/inference",
    )

    parser.add_argument(
        "--include-classes",
        nargs="+",
        type=int,
        default=[0, 1],
        help="Original YOLO classes included",
    )

    args = parser.parse_args()

    runs_root = Path(args.runs_root)

    default_class_names = {
        0: "building",
        1: "road",
    }

    summary_rows: list[dict] = []

    print("\n" + "=" * 100)
    print("[YOLO LATENCY BENCHMARK]")
    print("=" * 100)
    print(f"[INFO] runs_root={runs_root}")
    print(f"[INFO] runs={args.run_names}")
    print(
        f"[INFO] n_samples={args.n_samples} | "
        f"discard_first={args.discard_first} | "
        f"keep_last={args.keep_last}"
    )

    for run_name in args.run_names:
        run_dir = runs_root / run_name
        weights_path = run_dir / "weights" / "best.pt"
        args_yaml = run_dir / "args.yaml"

        print("\n" + "-" * 100)
        print(f"[RUN] {run_name}")
        print("-" * 100)

        if not run_dir.exists():
            raise FileNotFoundError(f" run_dir does not exist: {run_dir}")

        if not weights_path.exists():
            raise FileNotFoundError(f" best.pt does not exist: {weights_path}")

        if not args_yaml.exists():
            raise FileNotFoundError(f"args.yaml does not exist: {args_yaml}")

        cfg = _load_cfg_from_run_dir(
            run_dir,
            default_data_root=args.data_root,
            default_use_aois=args.use_aois,
            default_val_ratio=args.val_ratio,
            default_image_copy_format=args.image_copy_format,
            default_conf_thres=args.conf_thres,
            default_include_classes=args.include_classes,
            default_class_names=default_class_names,
        )

        yolo_dst = build_yolo_dataset(cfg)
        print(f"[OK] dataset YOLO ready: {yolo_dst}")

        val_samples = _build_val_samples_from_yolo_dataset(yolo_dst, cfg)
        print(f"[OK] val_samples reconstructed: {len(val_samples)}")

        out_dir = run_dir / args.out_name

        generate_yolo_qc(
            cfg=cfg,
            weights_path=weights_path,
            val_samples=val_samples,
            out_dir=out_dir,
            n_samples=args.n_samples,
            conf_thres=args.conf_thres,
        )

        latency_csv = out_dir / "latency_per_sample.csv"

        summary = _summarise_latency_csv(
            latency_csv,
            discard_first=args.discard_first,
            keep_last=args.keep_last,
            run_name=run_name,
        )

        summary_rows.append(summary)

        print(
            f"[OK] Summary {run_name}: "
            f"inference_ms_mean_kept={summary['inference_ms_mean_kept']:.3f} "
            f"ms/img sobre {summary['n_kept']} muestras"
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = runs_root / "yolo_latency_summary_last10.csv"
    summary_df.to_csv(summary_csv, index=False, encoding="utf-8")

    print("\n" + "=" * 100)
    print("[OK] Benchmark YOLO completed")
    print(f"[OK] Global summary: {summary_csv}")
    print("=" * 100)

    if len(summary_df):
        print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
