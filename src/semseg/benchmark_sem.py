from __future__ import annotations

import argparse
import json
import re
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from src.config.semseg import SemSegConfig
from src.semseg.build_dataset import build_semseg_dataset
from src.semseg.models.factory import apply_model_defaults
from src.semseg.inference import run_semseg_inference

try:
    import yaml
except Exception:
    yaml = None


# -----------------------------------------------------------------------------
# Robust configuration loading
# -----------------------------------------------------------------------------

def _maybe_int_key_dict(d):
    """
    Convert numeric string keys, such as ``"0"``, ``"1"``, and ``"2"``,
    to integers.

    Non-dictionary inputs and non-numeric keys are returned unchanged.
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
    Normalize configuration fields after loading them from JSON or YAML.

    This function restores field types that may have changed during
    serialization and deserialization.
    """
    cfg_dict = dict(cfg_dict)

    # JSON serializes numeric dictionary keys as strings.
    for field_name in [
        "class_names",
        "class_id_to_name",
        "class_id_to_color",
    ]:
        if (
            field_name in cfg_dict
            and isinstance(cfg_dict[field_name], dict)
        ):
            cfg_dict[field_name] = _maybe_int_key_dict(
                cfg_dict[field_name]
            )

    # Ensure that class identifiers are represented as integers.
    if (
        "include_classes" in cfg_dict
        and isinstance(cfg_dict["include_classes"], (list, tuple))
    ):
        cfg_dict["include_classes"] = [
            int(x)
            for x in cfg_dict["include_classes"]
        ]

    return cfg_dict


def _dict_to_semseg_cfg(cfg_dict: dict):
    """
    Reconstruct a ``SemSegConfig`` instance from a configuration dictionary.

    If the configuration is incompatible with the current
    ``SemSegConfig`` definition, return a ``SimpleNamespace`` as a
    compatibility fallback.
    """
    cfg_dict = _normalize_cfg_dict(cfg_dict)

    try:
        valid_fields = {
            f.name
            for f in fields(SemSegConfig)
        }
        filtered = {
            k: v
            for k, v in cfg_dict.items()
            if k in valid_fields
        }

        return SemSegConfig(**filtered)

    except Exception as e:
        print(
            "[WARN] SemSegConfig could not be reconstructed "
            f"directly: {e}"
        )
        print(
            "[WARN] Using SimpleNamespace as a compatibility fallback."
        )

        return SimpleNamespace(**cfg_dict)


def _load_cfg_from_run_dir(run_dir: Path):
    """
    Load a semantic segmentation experiment configuration from
    ``cfg.json`` or ``cfg.yaml``.

    The JSON configuration is preferred. The YAML configuration is used
    as a fallback when ``cfg.json`` is unavailable.

    Returns:
        Reconstructed and normalized experiment configuration.
    """
    cfg_json = run_dir / "cfg.json"
    cfg_yaml = run_dir / "cfg.yaml"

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
            f"Neither cfg.json nor cfg.yaml was found in: {run_dir}"
        )

    cfg = _dict_to_semseg_cfg(cfg_dict)

    # The experiment runner saves the configuration before applying
    # model-specific defaults. Reapply them after loading the configuration
    # to reproduce the settings used during training.
    apply_model_defaults(cfg)

    return cfg


# -----------------------------------------------------------------------------
# Experiment run discovery
# -----------------------------------------------------------------------------

def _parse_run_name(run_dir: Path) -> tuple[int, str]:
    """
    Parse the resolution and model name from an experiment directory.

    Expected naming examples:

        semseg_res1024_unet
        semseg_res768_segformer
        semseg_res640_deeplabv3

    Returns:
        Tuple containing the input resolution and model name.
    """
    name = run_dir.name
    m = re.match(r"semseg_res(\d+)_(.+)$", name)

    if not m:
        return 10**9, name

    resolution = int(m.group(1))
    model_name = m.group(2)

    return resolution, model_name


def _find_semseg_runs(base_dir: Path) -> list:
    """
    Discover semantic segmentation experiment directories matching the
    ``semseg_res*_*`` naming convention.

    Unrelated directories are excluded from the result.

    Returns:
        List of experiment directories sorted by resolution and model name.
    """
    if not base_dir.exists():
        raise FileNotFoundError(
            f"Base directory not found: {base_dir}"
        )

    runs = [
        p
        for p in base_dir.iterdir()
        if p.is_dir()
        and re.match(r"semseg_res\d+_.+", p.name)
    ]

    runs = sorted(
        runs,
        key=lambda p: _parse_run_name(p),
    )

    if len(runs) == 0:
        raise RuntimeError(
            f"No semseg_res*_* experiment directories were found in: "
            f"{base_dir}"
        )

    return runs


def _find_best_checkpoint(run_dir: Path) -> Path:
    """
    Locate the preferred checkpoint for a semantic segmentation run.

    The best checkpoint is selected when available. Otherwise, the latest
    checkpoint is used as a fallback.

    Returns:
        Path to ``best.pt`` or ``last.pt``.
    """
    candidates = [
        run_dir / "weights" / "best.pt",
        run_dir / "weights" / "last.pt",
    ]

    for ckpt in candidates:
        if ckpt.exists():
            return ckpt

    raise FileNotFoundError(
        f"Neither best.pt nor last.pt was found in: "
        f"{run_dir / 'weights'}"
    )


# -----------------------------------------------------------------------------
# Main entry point
# -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Latency benchmark for the nine semantic segmentation models"
        )
    )
    parser.add_argument(
        "--base-dir",
        type=str,
        default=r"C:\Users\alber\Documents\TFM\runs\semseg\exp23-05",
        help=(
            "Directory containing the nine "
            "semseg_res*_<model> experiment runs"
        ),
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=15,
        help=(
            "Number of samples to measure. A value of 15 is recommended "
            "when the first five measurements will be discarded as warm-up."
        ),
    )
    parser.add_argument(
        "--out-name",
        type=str,
        default="latency_benchmark_15",
        help=(
            "Name of the benchmark output subdirectory created within "
            "each experiment run"
        ),
    )
    parser.add_argument(
        "--only",
        type=str,
        default=None,
        help=(
            "Optional substring used to filter experiment directory names. "
            "Examples: --only unet, --only res768, --only deeplabv3"
        ),
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help=(
            "Skip an experiment when latency_per_sample.csv already exists "
            "in its output directory"
        ),
    )

    args = parser.parse_args()

    base_dir = Path(args.base_dir)
    runs = _find_semseg_runs(base_dir)

    if args.only is not None:
        runs = [
            p
            for p in runs
            if args.only.lower() in p.name.lower()
        ]

        if len(runs) == 0:
            raise RuntimeError(
                f"The --only={args.only!r} filter did not match "
                "any experiment runs."
            )

    print("\n" + "=" * 100)
    print("[SEMANTIC SEGMENTATION LATENCY BENCHMARK]")
    print("=" * 100)
    print(f"[INFO] Base directory: {base_dir}")
    print(f"[INFO] Experiment runs discovered: {len(runs)}")
    print(f"[INFO] Number of samples: {args.n_samples}")
    print(f"[INFO] Output directory name: {args.out_name}")
    print("=" * 100)

    summary_rows: list[dict] = []

    for k, run_dir in enumerate(runs, start=1):
        resolution, model_name_from_dir = _parse_run_name(
            run_dir
        )
        out_dir = run_dir / args.out_name
        latency_csv = out_dir / "latency_per_sample.csv"

        print("\n" + "-" * 100)
        print(f"[{k}/{len(runs)}] RUN: {run_dir.name}")
        print("-" * 100)

        if args.skip_existing and latency_csv.exists():
            print(
                f"[SKIP] Existing benchmark output found: {latency_csv}"
            )
            summary_rows.append(
                {
                    "run_name": run_dir.name,
                    "resolution_from_dir": resolution,
                    "model_from_dir": model_name_from_dir,
                    "run_dir": str(run_dir),
                    "out_dir": str(out_dir),
                    "latency_csv": str(latency_csv),
                    "status": "skipped_existing",
                    "error": "",
                }
            )
            continue

        try:
            cfg = _load_cfg_from_run_dir(run_dir)

            print(
                f"[INFO] cfg.run_name: "
                f"{getattr(cfg, 'run_name', '')}"
            )
            print(
                f"[INFO] cfg.model_name: "
                f"{getattr(cfg, 'model_name', '')}"
            )
            print(
                f"[INFO] Resolution parsed from directory: {resolution}"
            )
            print(
                f"[INFO] Model parsed from directory: "
                f"{model_name_from_dir}"
            )

            weights_path = _find_best_checkpoint(run_dir)
            print(
                f"[OK] Checkpoint selected: {weights_path}"
            )

            # Build the dataset using the saved experiment configuration.
            # run_semseg_inference requires a fully initialized validation
            # dataset.
            train_ds, val_ds = build_semseg_dataset(cfg)
            print(
                f"[OK] Validation dataset prepared | n={len(val_ds)}"
            )

            run_semseg_inference(
                cfg=cfg,
                weights_path=weights_path,
                ds=val_ds,
                out_dir=out_dir,
                n_samples=args.n_samples,
            )

            summary_rows.append(
                {
                    "run_name": run_dir.name,
                    "resolution_from_dir": resolution,
                    "model_from_dir": model_name_from_dir,
                    "cfg_model_name": str(
                        getattr(cfg, "model_name", "")
                    ),
                    "run_dir": str(run_dir),
                    "weights_path": str(weights_path),
                    "out_dir": str(out_dir),
                    "latency_csv": str(latency_csv),
                    "status": "ok",
                    "error": "",
                }
            )

        except Exception as e:
            print(
                f"[ERROR] Experiment run {run_dir.name} failed: {e}"
            )
            summary_rows.append(
                {
                    "run_name": run_dir.name,
                    "resolution_from_dir": resolution,
                    "model_from_dir": model_name_from_dir,
                    "cfg_model_name": "",
                    "run_dir": str(run_dir),
                    "weights_path": "",
                    "out_dir": str(out_dir),
                    "latency_csv": str(latency_csv),
                    "status": "error",
                    "error": repr(e),
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = base_dir / "benchmark_sem_summary.csv"

    summary_df.to_csv(
        summary_csv,
        index=False,
        encoding="utf-8",
    )

    print("\n" + "=" * 100)
    print("[OK] Semantic segmentation benchmark completed")
    print(f"[OK] Summary CSV: {summary_csv}")
    print("=" * 100)

    n_ok = (
        int((summary_df["status"] == "ok").sum())
        if len(summary_df)
        else 0
    )
    n_err = (
        int((summary_df["status"] == "error").sum())
        if len(summary_df)
        else 0
    )
    n_skip = (
        int(
            (
                summary_df["status"]
                == "skipped_existing"
            ).sum()
        )
        if len(summary_df)
        else 0
    )

    print(
        f"[SUMMARY] completed={n_ok} | "
        f"skipped={n_skip} | "
        f"errors={n_err}"
    )


if __name__ == "__main__":
    main()