from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from src.config.rt import RFDetrSegConfig
from src.rt.build_dataset import build_rf_dataset
from src.rt.trainer import train_rfdetr_seg
from src.rt.inference import run_rfdetr_seg_inference
from src.rt.evaluator import evaluate_rfdetr_best_checkpoint_full


# ---------------------------------------------------------------------
# Import prevent_sleep from the preferred utility location.
# ---------------------------------------------------------------------
try:
    from src.utils.power import prevent_sleep
except Exception:
    from contextlib import contextmanager

    @contextmanager
    def prevent_sleep(prevent_display: bool = True):
        yield


def _get_run_dir(cfg: RFDetrSegConfig) -> Path:
    return Path(cfg.runs_dir) / "rt" / cfg.run_name


def _to_jsonable(x):
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, tuple):
        return [_to_jsonable(v) for v in x]
    if isinstance(x, list):
        return [_to_jsonable(v) for v in x]
    if isinstance(x, dict):
        return {str(k): _to_jsonable(v) for k, v in x.items()}
    return x


def save_cfg(cfg: RFDetrSegConfig, run_dir: Path) -> None:
    """Save the run configuration as JSON and, when available, YAML."""
    run_dir.mkdir(parents=True, exist_ok=True)

    cfg_dict = asdict(cfg)
    cfg_dict = _to_jsonable(cfg_dict)

    (run_dir / "cfg.json").write_text(
        json.dumps(cfg_dict, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    try:
        import yaml  # type: ignore
        (run_dir / "cfg.yaml").write_text(
            yaml.safe_dump(cfg_dict, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
    except Exception:
        pass


def _build_model_from_cfg(
    cfg: RFDetrSegConfig,
    pretrain_weights: str | None = None,
):
    """
    Instantiate the RF-DETR Seg model selected by cfg.model_name.

    If pretrain_weights is provided, load that checkpoint for initialization
    or inference.
    """
    name = str(cfg.model_name).strip().lower()

    kwargs = {}
    if pretrain_weights is not None:
        kwargs["pretrain_weights"] = str(pretrain_weights)

    if not cfg.pretrained and pretrain_weights is None:
        raise NotImplementedError(
            "cfg.pretrained=False is not supported by this runner. "
            "For inference or evaluation with a trained checkpoint, use pretrain_weights."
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
        f"Unsupported RF-DETR Seg model_name: {cfg.model_name}. "
        f"Use one of: rfdetr-seg-nano|small|medium|large|xlarge|2xlarge"
    )


def run_rfdetr_seg(cfg: RFDetrSegConfig) -> Path:
    """
        Run the RF-DETR segmentation pipeline:
            1) create the run directory
            2) save the configuration
            3) build the derived COCO dataset in data/derived/rt/
            4) instantiate the RF-DETR model
            5) train through the framework wrapper
            6) evaluate the best checkpoint with full COCO evaluation
            7) generate visual QC on the cached validation split

        Notes:
        - QC uses dataset_dir/valid/_annotations.coco.json.
        - Full evaluation is saved as best_checkpoint_full_eval.json and
            best_checkpoint_full_eval.txt.
    """
    run_dir = _get_run_dir(cfg)

    print("\n" + "=" * 100)
    print(f"[RF-DETR SEG RUN] {cfg.run_name}")
    print("=" * 100)

    save_cfg(cfg, run_dir)
    print(f"[OK] cfg saved to: {run_dir / 'cfg.json'}")

    dataset_dir = build_rf_dataset(cfg)
    print(f"[OK] dataset cache ready at: {dataset_dir}")

    model = _build_model_from_cfg(cfg)
    print(f"[OK] Model instantiated: {cfg.model_name} | pretrained={cfg.pretrained}")

    # RF-DETR provides the trainer; protect the long-running section from sleep.
    with prevent_sleep(prevent_display=True):
        out_dir = train_rfdetr_seg(
            cfg=cfg,
            model=model,
            dataset_dir=dataset_dir,
            output_dir=cfg.output_dir or run_dir,
        )

        out_dir = Path(out_dir)

        # ------------------------------------------------------------
        # Full COCO evaluation of the best checkpoint.
        # ------------------------------------------------------------
        # Keep checkpoint_best_regular.pth for benchmark compatibility. To use
        # the global best checkpoint (regular versus EMA), use:
        #   checkpoint_best_total.pth
        best_ckpt = out_dir / "checkpoint_best_regular.pth"
        if not best_ckpt.exists():
            raise FileNotFoundError(
                f"Expected full-evaluation checkpoint not found: {best_ckpt}"
            )

        full_eval = evaluate_rfdetr_best_checkpoint_full(
            run_dir=out_dir,
            checkpoint_path=best_ckpt,
            score_thr=0.001,   # keep low for COCO evaluation
            mask_thr=0.5,
            verbose=False,
        )

        print(f"[OK] Full eval RF-DETR saved to: {out_dir / 'best_checkpoint_full_eval.json'}")
        print(
            f"[OK] Full eval summary | "
            f"bbox mAP50-95={full_eval['bbox_map_5095']:.4f} | "
            f"segm mAP50-95={full_eval['segm_map_5095']:.4f} | "
            f"inference_ms={full_eval['inference_ms']:.3f}"
        )

        # ------------------------------------------------------------
        # QC / inferencia visual sobre valid
        # ------------------------------------------------------------
        # Reuse the model object from training. To make QC use exactly the
        # evaluated checkpoint, rebuild it with pretrain_weights=best_ckpt.
        qc_dir = out_dir / "qc_pred"
        run_rfdetr_seg_inference(
            cfg=cfg,
            model=model,
            dataset_dir=dataset_dir,
            out_dir=qc_dir,
            n_samples=10,
            score_thr=getattr(cfg, "metric_score_thr", 0.5),
        )
        print(f"[OK] QC generated at: {qc_dir}")

    print(f"[OK] RF-DETR Seg training finished: {out_dir}")
    return out_dir


# Backward-compatible entry point for existing callers.
run_rtdetr_seg = run_rfdetr_seg