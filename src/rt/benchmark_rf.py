from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from src.rt.build_dataset import build_rf_dataset
from src.rt.inference import run_rfdetr_seg_inference

try:
    import yaml
except Exception:
    yaml = None


# -----------------------------------------------------------------------------
# Configuration loading helpers
# -----------------------------------------------------------------------------

def _maybe_int_key_dict(d):
    """
    Convert numeric string keys, such as ``"0"``, ``"1"``, and ``"2"``,
    to integers.

    Non-numeric keys and non-dictionary inputs are returned unchanged.
    """
    if not isinstance(d, dict):
        return d

    out = {}

    for k, v in d.items():
        try:
            k2 = int(k)
        except Exception:
            k2 = k

        out[k2] = v

    return out


def _normalize_cfg_dict(cfg_dict: dict) -> dict:
    """
    Restore configuration field types that may be altered during JSON
    serialization and deserialization.

    In particular, JSON converts integer dictionary keys to strings.
    This function restores the key and value types expected by the
    inference pipeline.
    """
    cfg_dict = dict(cfg_dict)

    if (
        "class_names" in cfg_dict
        and isinstance(cfg_dict["class_names"], dict)
    ):
        cfg_dict["class_names"] = _maybe_int_key_dict(
            cfg_dict["class_names"]
        )

    if (
        "include_classes" in cfg_dict
        and isinstance(cfg_dict["include_classes"], (list, tuple))
    ):
        cfg_dict["include_classes"] = [
            int(x)
            for x in cfg_dict["include_classes"]
        ]

    for field in [
        "class_id_to_name",
        "class_id_to_color",
        "txt2coco",
        "coco2txt",
    ]:
        if field in cfg_dict and isinstance(cfg_dict[field], dict):
            cfg_dict[field] = _maybe_int_key_dict(
                cfg_dict[field]
            )

    return cfg_dict


def _load_cfg_from_run_dir(run_dir: Path):
    """
    Load the experiment configuration from the run directory and
    normalize its field types.

    The JSON configuration is preferred. The YAML configuration is used
    as a fallback when ``cfg.json`` is unavailable.

    Returns:
        Configuration represented as a ``SimpleNamespace``.
    """
    cfg_json = run_dir / "cfg.json"
    cfg_yaml = run_dir / "cfg.yaml"

    cfg_dict = None

    if cfg_json.exists():
        cfg_dict = json.loads(
            cfg_json.read_text(encoding="utf-8")
        )
        print(
            f"[OK] Configuration loaded from: {cfg_json}"
        )

    elif cfg_yaml.exists():
        if yaml is None:
            raise RuntimeError(
                f"{cfg_yaml} exists, but PyYAML is not available "
                "in the current environment."
            )

        cfg_dict = yaml.safe_load(
            cfg_yaml.read_text(encoding="utf-8")
        )
        print(
            f"[OK] Configuration loaded from: {cfg_yaml}"
        )

    else:
        raise FileNotFoundError(
            f"Neither cfg.json nor cfg.yaml was found in {run_dir}"
        )

    cfg_dict = _normalize_cfg_dict(cfg_dict)

    return SimpleNamespace(**cfg_dict)


# -----------------------------------------------------------------------------
# Model reconstruction helpers
# -----------------------------------------------------------------------------

def _build_model_from_cfg(
    cfg,
    pretrain_weights: str | None = None,
):
    """
    Instantiate an RF-DETR segmentation model from ``cfg.model_name``.

    When ``pretrain_weights`` is provided, the specified checkpoint is
    used to initialize the model for inference or benchmarking.

    Returns:
        Instantiated RF-DETR segmentation model.
    """
    name = str(cfg.model_name).strip().lower()

    kwargs = {}

    if pretrain_weights is not None:
        kwargs["pretrain_weights"] = str(pretrain_weights)

    if (
        not getattr(cfg, "pretrained", True)
        and pretrain_weights is None
    ):
        raise NotImplementedError(
            "cfg.pretrained=False is not currently supported by this "
            "script. Provide pretrain_weights for inference or benchmarking."
        )

    if name == "rfdetr-seg-nano":
        from rfdetr import RFDETRSegNano

        return RFDETRSegNano(**kwargs)

    if name == "rfdetr-seg-small":
        from rfdetr import RFDETRSegSmall

        return RFDETRSegSmall(**kwargs)

    if name == "rfdetr-seg-medium":
        from rfdetr import RFDETRSegMedium

        return RFDETRSegMedium(**kwargs)

    if name == "rfdetr-seg-large":
        from rfdetr import RFDETRSegLarge

        return RFDETRSegLarge(**kwargs)

    if name == "rfdetr-seg-xlarge":
        from rfdetr import RFDETRSegXLarge

        return RFDETRSegXLarge(**kwargs)

    if name == "rfdetr-seg-2xlarge":
        from rfdetr import RFDETRSeg2XLarge

        return RFDETRSeg2XLarge(**kwargs)

    raise ValueError(
        f"Unsupported RF-DETR segmentation model name: {cfg.model_name}. "
        "Expected one of: rfdetr-seg-nano|small|medium|large|xlarge|2xlarge"
    )


# -----------------------------------------------------------------------------
# Main entry point
# -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Small RF-DETR segmentation latency benchmark"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=(
            r"C:\Users\alber\Documents\cv_proyect\runs\rt"
            r"\instseg_rfdetr_seg_noaug\checkpoint_best_regular.pth"
        ),
        help="Path to checkpoint_best_regular.pth",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=15,
        help="Number of reproducibly selected samples to evaluate",
    )
    parser.add_argument(
        "--score-thr",
        type=float,
        default=None,
        help=(
            "Confidence threshold used for visual quality control. "
            "Defaults to cfg.metric_score_thr"
        ),
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help=(
            "Output directory. Defaults to "
            "<run_dir>/latency_benchmark"
        ),
    )

    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    run_dir = checkpoint_path.parent

    # Load the configuration associated with the selected run.
    cfg = _load_cfg_from_run_dir(run_dir)
    print(f"[INFO] model_name={cfg.model_name}")

    # Rebuild the derived dataset when required.
    dataset_dir = build_rf_dataset(cfg)
    print(
        f"[OK] Dataset cache available at: {dataset_dir}"
    )

    # Reconstruct the model using the checkpoint from the selected run.
    model = _build_model_from_cfg(
        cfg,
        pretrain_weights=str(checkpoint_path),
    )
    print(
        f"[OK] Model loaded from checkpoint: {checkpoint_path}"
    )

    # Prepare the benchmark output directory.
    out_dir = (
        Path(args.out_dir)
        if args.out_dir is not None
        else run_dir / "latency_benchmark"
    )
    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Run the latency benchmark and generate visual quality-control outputs.
    # Timing measurements cover only the internal model forward pass.
    run_rfdetr_seg_inference(
        cfg=cfg,
        model=model,
        dataset_dir=dataset_dir,
        out_dir=out_dir,
        n_samples=args.n_samples,
        score_thr=args.score_thr,
    )

    print("\n" + "=" * 100)
    print("[OK] RF-DETR segmentation benchmark completed")
    print(f"[OK] Results saved to: {out_dir}")
    print(
        f"[OK] Expected CSV output: "
        f"{out_dir / 'latency_per_sample.csv'}"
    )
    print("=" * 100)


if __name__ == "__main__":
    main()