# src/instseg/runner.py

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path

from src.config.instseg import InstSegConfig
from src.instseg.build_dataset import build_instseg_datasets
from src.instseg.models.factory import build_instseg_model
from src.instseg.trainer import train_instseg
from src.instseg.inference import run_instseg_inference


# ---------------------------------------------------------------------
# Import prevent_sleep from the preferred utility location.
# ---------------------------------------------------------------------
try:
    # Preferred location: src/utils/power.py
    from src.utils.power import prevent_sleep

except Exception:
    try:
        # Alternative location retained for backwards compatibility.
        from src.utils.utils import prevent_sleep  # type: ignore

    except Exception:
        # Fallback implementation when the utility is unavailable.
        # Training will continue without sleep prevention.
        from contextlib import contextmanager

        @contextmanager
        def prevent_sleep(prevent_display: bool = True):
            yield


def _get_run_dir(cfg: InstSegConfig) -> Path:
    return Path(cfg.runs_dir) / "instseg" / cfg.run_name


def _to_jsonable(x):
    """
    Convert non-JSON-native objects to JSON-serializable values.
    """
    if isinstance(x, Path):
        return str(x)

    if isinstance(x, tuple):
        return [_to_jsonable(v) for v in x]

    if isinstance(x, list):
        return [_to_jsonable(v) for v in x]

    if isinstance(x, dict):
        return {
            str(k): _to_jsonable(v)
            for k, v in x.items()
        }

    return x


def save_cfg(
    cfg: InstSegConfig,
    run_dir: Path,
) -> None:
    """
    Save the experiment configuration inside the run directory.

    The configuration is always exported as JSON and, when the
    required dependency is available, also exported as YAML.
    """
    run_dir.mkdir(parents=True, exist_ok=True)

    if is_dataclass(cfg):
        cfg_dict = asdict(cfg)
    else:
        cfg_dict = getattr(cfg, "__dict__", None)

        if cfg_dict is None:
            raise TypeError(
                "cfg is not a dataclass and does not expose a serializable __dict__"
            )

    cfg_dict = _to_jsonable(cfg_dict)

    # Always export JSON.
    (run_dir / "cfg.json").write_text(
        json.dumps(
            cfg_dict,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # Optionally export YAML.
    try:
        import yaml  # type: ignore

        (run_dir / "cfg.yaml").write_text(
            yaml.safe_dump(
                cfg_dict,
                sort_keys=False,
                allow_unicode=True,
            ),
            encoding="utf-8",
        )

    except Exception:
        pass


def run_instseg(
    cfg: InstSegConfig,
) -> Path:
    """
    Standard instance segmentation experiment runner.

    Pipeline:

        1. Create the run directory.
        2. Save the experiment configuration.
        3. Build training and validation datasets.
        4. Build the model.
        5. Train the model.
        6. Run quality-control inference using ``best.pt`` when available.

    Notes:
        - Uses ``prevent_sleep()`` during training when supported
          by the operating system.
    """
    run_dir = _get_run_dir(cfg)

    print("\n" + "=" * 100)
    print(f"[INSTSEG RUN] {cfg.run_name}")
    print("=" * 100)

    # Save configuration before training.
    save_cfg(cfg, run_dir)

    print(
        f"[OK] Configuration saved to: {run_dir / 'cfg.json'}"
    )

    # Build datasets.
    train_ds, val_ds = build_instseg_datasets(cfg)

    print(
        f"[OK] Datasets created: train={len(train_ds)} "
        f"validation={len(val_ds)}"
    )

    # Build model.
    model = build_instseg_model(cfg)

    print(
        f"[OK] Model: {cfg.model_name} | "
        f"pretrained={getattr(cfg, 'pretrained', None)}"
    )

    # Train the model while preventing system sleep when supported.
    with prevent_sleep(prevent_display=True):
        out_dir = train_instseg(
            cfg,
            train_ds,
            val_ds,
            model,
        )

        # Run quality-control inference using the best checkpoint
        # when available.
        best_ckpt = Path(out_dir) / "weights" / "best.pt"

        if best_ckpt.exists():
            qc_dir = Path(out_dir) / "qc_pred"

            run_instseg_inference(
                cfg=cfg,
                weights_path=best_ckpt,
                ds=val_ds,
                out_dir=qc_dir,
                n_samples=10,
            )

            print(
                f"[OK] Quality-control outputs generated in: {qc_dir}"
            )

        else:
            print(
                "[WARN] best.pt was not found. "
                "Quality-control inference was skipped."
            )

    return Path(out_dir)