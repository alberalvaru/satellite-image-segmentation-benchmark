# src/semseg/runner.py
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from src.config.semseg import SemSegConfig
from src.semseg.build_dataset import build_semseg_dataset
from src.semseg.models.factory import apply_model_defaults, build_semseg_model
from src.semseg.train_semseg import train_semseg
from src.semseg.inference import run_semseg_inference


# ---------------------------------------------------------------------
# Import prevent_sleep from the preferred utility location.
# ---------------------------------------------------------------------
try:
    # recommended: src/utils/power.py
    from src.utils.power import prevent_sleep
except Exception:
    try:
        # If you saved it as src/utils/utils.py
        from src.utils.utils import prevent_sleep  # type: ignore
    except Exception:
        # Fallback: continue without sleep prevention if the utility is absent.
        from contextlib import contextmanager

        @contextmanager
        def prevent_sleep(prevent_display: bool = True):
            yield


def _get_run_dir(cfg: SemSegConfig) -> Path:
    return Path(cfg.runs_dir) / "semseg" / cfg.run_name


def _to_jsonable(x):
    """Convert tuples and Paths to JSON-serializable values."""
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, tuple):
        return [_to_jsonable(v) for v in x]
    if isinstance(x, list):
        return [_to_jsonable(v) for v in x]
    if isinstance(x, dict):
        return {str(k): _to_jsonable(v) for k, v in x.items()}
    return x


def save_cfg(cfg: SemSegConfig, run_dir: Path) -> None:
    """Save cfg.json and, when available, cfg.yaml inside the run directory."""
    run_dir.mkdir(parents=True, exist_ok=True)

    cfg_dict = asdict(cfg)
    cfg_dict = _to_jsonable(cfg_dict)

    # JSON (siempre)
    (run_dir / "cfg.json").write_text(
        json.dumps(cfg_dict, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    # YAML (optional, if PyYAML is installed)
    try:
        import yaml  # type: ignore
        (run_dir / "cfg.yaml").write_text(
            yaml.safe_dump(cfg_dict, sort_keys=False, allow_unicode=True),
            encoding="utf-8"
        )
    except Exception:
        pass


def run_semseg(cfg: SemSegConfig) -> Path:
    """
        Standard semantic-segmentation runner:
            1) create the run directory
            2) save the configuration
            3) build datasets
            4) build the model
            5) train
            6) run QC/inference with best.pt

        The training section uses prevent_sleep() on Windows.
    """
    run_dir = _get_run_dir(cfg)

    print("\n" + "=" * 100)
    print(f"[SEMSEG RUN] {cfg.run_name}")
    print("=" * 100)

    # 1) saves cfg for reproducibility 
    save_cfg(cfg, run_dir)
    print(f"[OK] cfg saved in: {run_dir / 'cfg.json'}")

    apply_model_defaults(cfg)   # Resolve normalization defaults for the model.
    model = build_semseg_model(cfg)
    train_ds, val_ds = build_semseg_dataset(cfg)

    # 2) Train and run QC while preventing system sleep.
    with prevent_sleep(prevent_display=True):
        out_dir = train_semseg(cfg, train_ds, val_ds, model)

        # 3) inference/QC (uses best.pt if it exists )
        best_ckpt = Path(out_dir) / "weights" / "best.pt"
        if best_ckpt.exists():
            qc_dir = Path(out_dir) / "qc_pred"
            run_semseg_inference(
                cfg=cfg,
                weights_path=best_ckpt,
                ds=val_ds,
                out_dir=qc_dir,
                n_samples=10,
            )
            print(f"[OK] QC generated in: {qc_dir}")
        else:
            print("[WARN] No exists best.pt, no QC is executed.")

    return Path(out_dir)