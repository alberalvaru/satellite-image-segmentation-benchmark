from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from tqdm import tqdm

from src.yolo.yolo_inference_coco_results import (
    run_yolo_inference_coco_results,
)
from src.utils.coco_export import export_to_coco
from src.utils.coco_eval import (
    run_coco_eval_bbox,
    run_coco_eval_segm,
)


def _evaluate_best_checkpoint_full(
    cfg,
    best_ckpt: Path,
    train_dir: Path,
    gt_json: Path,
    val_samples: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Evaluate the best checkpoint using the complete COCO evaluation
    protocol.

    The evaluation includes:

    - Bounding-box mAP50-95 and mAP50.
    - Segmentation mAP50-95 and mAP50.
    - Per-class segmentation metrics.
    - Mean inference latency.

    The following files are saved in the training run directory:

    - ``best_checkpoint_full_eval.json``
    - ``best_checkpoint_full_eval.txt``

    Args:
        cfg:
            YOLO experiment configuration.
        best_ckpt:
            Path to the checkpoint selected as the best model.
        train_dir:
            Path to the training run directory.
        gt_json:
            Path to the COCO ground-truth annotation file.
        val_samples:
            Validation sample metadata used for inference and evaluation.

    Returns:
        Dictionary containing the aggregate COCO metrics, per-class
        segmentation metrics, and mean inference latency.
    """
    train_dir = Path(train_dir)
    best_ckpt = Path(best_ckpt)
    gt_json = Path(gt_json)

    best_pred_json = train_dir / "_best_pred.coco.json"
    best_latency_csv = train_dir / "_best_pred_latency.csv"

    if best_pred_json.exists():
        best_pred_json.unlink()

    if best_latency_csv.exists():
        best_latency_csv.unlink()

    # ------------------------------------------------------------
    # 1) Run inference with the best checkpoint and export COCO results
    # ------------------------------------------------------------
    _, _pred_instances, latency_df = run_yolo_inference_coco_results(
        cfg=cfg,
        weights_path=best_ckpt,
        samples=val_samples,
        out_json=best_pred_json,
        latency_csv=best_latency_csv,
        include_segmentation=True,
        conf_thres=0.001,
    )

    # ------------------------------------------------------------
    # 2) Run the complete COCO evaluation
    # ------------------------------------------------------------
    bbox_stats = run_coco_eval_bbox(
        gt_json=gt_json,
        pred_json=best_pred_json,
    )
    segm_stats, segm_per_class = run_coco_eval_segm(
        gt_json=gt_json,
        pred_json=best_pred_json,
        return_per_class=True,
    )

    mean_inference_ms = float("nan")

    if (
        latency_df is not None
        and len(latency_df) > 0
        and "inference_ms" in latency_df.columns
    ):
        try:
            last_image_id = latency_df.iloc[-1]["image_id"]

            if (
                isinstance(last_image_id, str)
                and last_image_id == "MEAN"
            ):
                mean_inference_ms = float(
                    latency_df.iloc[-1]["inference_ms"]
                )
            else:
                mean_inference_ms = float(
                    latency_df["inference_ms"].mean()
                )
        except Exception:
            pass

    summary = {
        "ckpt_name": best_ckpt.name,
        "bbox_map_5095": float(bbox_stats[0]),
        "bbox_map50": float(bbox_stats[1]),
        "segm_map_5095": float(segm_stats[0]),
        "segm_map50": float(segm_stats[1]),
        "segm_per_class": segm_per_class,
        "inference_ms": mean_inference_ms,
    }

    # ------------------------------------------------------------
    # 3) Persist the evaluation summary in the run directory
    # ------------------------------------------------------------
    out_json = train_dir / "best_checkpoint_full_eval.json"
    out_txt = train_dir / "best_checkpoint_full_eval.txt"

    out_json.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    txt_lines = [
        "=" * 80,
        "BEST CHECKPOINT - COMPLETE COCO EVALUATION",
        "=" * 80,
        f"checkpoint: {summary['ckpt_name']}",
        "",
        f"bbox mAP50-95: {summary['bbox_map_5095']:.6f}",
        f"bbox mAP50:    {summary['bbox_map50']:.6f}",
        "",
        f"segm mAP50-95: {summary['segm_map_5095']:.6f}",
        f"segm mAP50:    {summary['segm_map50']:.6f}",
        "",
        f"inference_ms:  {summary['inference_ms']:.6f}",
        "=" * 80,
    ]

    out_txt.write_text(
        "\n".join(txt_lines),
        encoding="utf-8",
    )

    # Remove temporary files generated during the final evaluation.
    if best_pred_json.exists():
        best_pred_json.unlink()

    if best_latency_csv.exists():
        best_latency_csv.unlink()

    return summary


def evaluate_yolo_checkpoints(
    cfg,
    train_dir: Path,
    val_samples: list[dict[str, Any]],
):
    """
    Evaluate all ``epoch*.pt`` checkpoints using COCO bounding-box
    mAP50-95.

    After selecting the best checkpoint, run a complete bounding-box
    and segmentation evaluation and save the results in the training
    run directory.

    Args:
        cfg:
            YOLO experiment configuration.
        train_dir:
            Path to the training run directory.
        val_samples:
            Validation sample metadata used for inference and evaluation.

    Returns:
        Tuple containing:

        - The checkpoint selected as the best model.
        - The final training checkpoint.
        - The per-checkpoint evaluation results.
    """
    train_dir = Path(train_dir)
    weights_dir = train_dir / "weights"

    if not weights_dir.exists():
        raise FileNotFoundError(
            f"Weights directory not found: {weights_dir}"
        )

    epoch_ckpts = sorted(
        weights_dir.glob("epoch*.pt")
    )

    if len(epoch_ckpts) == 0:
        raise RuntimeError(
            f"No epoch*.pt checkpoints were found in {weights_dir}"
        )

    last_ckpt = weights_dir / "last.pt"

    if not last_ckpt.exists():
        raise FileNotFoundError(
            f"last.pt was not found in {weights_dir}"
        )

    # -------------------------------------------------------------------------
    # 1) Export the validation ground truth to COCO format once
    # -------------------------------------------------------------------------
    gt_json = train_dir / "_val_gt.coco.json"

    export_to_coco(
        cfg=cfg,
        samples=val_samples,
        out_path=gt_json,
        split_name="val_gt",
    )

    results: list[dict[str, Any]] = []

    for ckpt in tqdm(
        epoch_ckpts,
        desc="Evaluating YOLO checkpoints",
    ):
        tmp_pred_json = train_dir / "_tmp_pred.coco.json"
        tmp_latency_csv = train_dir / "_tmp_pred_latency.csv"

        if tmp_pred_json.exists():
            tmp_pred_json.unlink()

        if tmp_latency_csv.exists():
            tmp_latency_csv.unlink()

        # ------------------------------------------------------------
        # Run inference and export bounding-box and segmentation results
        # ------------------------------------------------------------
        _, _pred_instances, latency_df = (
            run_yolo_inference_coco_results(
                cfg=cfg,
                weights_path=ckpt,
                samples=val_samples,
                out_json=tmp_pred_json,
                latency_csv=tmp_latency_csv,
                include_segmentation=True,
            )
        )

        # ------------------------------------------------------------
        # Select the best checkpoint using bounding-box metrics only
        # ------------------------------------------------------------
        bbox_stats = run_coco_eval_bbox(
            gt_json=gt_json,
            pred_json=tmp_pred_json,
        )

        mean_inference_ms = float("nan")

        if (
            latency_df is not None
            and len(latency_df) > 0
            and "inference_ms" in latency_df.columns
        ):
            try:
                last_image_id = latency_df.iloc[-1]["image_id"]

                if (
                    isinstance(last_image_id, str)
                    and last_image_id == "MEAN"
                ):
                    mean_inference_ms = float(
                        latency_df.iloc[-1]["inference_ms"]
                    )
                else:
                    mean_inference_ms = float(
                        latency_df["inference_ms"].mean()
                    )
            except Exception:
                pass

        results.append(
            {
                "ckpt": ckpt,
                "ckpt_name": ckpt.name,
                "map_5095": float(bbox_stats[0]),
                "map50": float(bbox_stats[1]),
                "inference_ms": mean_inference_ms,
            }
        )

    # -------------------------------------------------------------------------
    # 2) Select the best checkpoint using bounding-box AP50-95
    # -------------------------------------------------------------------------
    best_row = max(
        results,
        key=lambda x: x["map_5095"],
    )
    best_ckpt = Path(best_row["ckpt"])

    # -------------------------------------------------------------------------
    # 3) Run and persist the complete evaluation of the best checkpoint
    # -------------------------------------------------------------------------
    best_full = _evaluate_best_checkpoint_full(
        cfg=cfg,
        best_ckpt=best_ckpt,
        train_dir=train_dir,
        gt_json=gt_json,
        val_samples=val_samples,
    )

    # -------------------------------------------------------------------------
    # 4) Display the checkpoint evaluation summary
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("YOLO CHECKPOINT EVALUATION RESULTS")
    print("=" * 80)

    for r in results:
        print(
            f"{r['ckpt_name']}: "
            f"bbox mAP50-95={r['map_5095']:.4f} | "
            f"bbox mAP50={r['map50']:.4f} | "
            f"inference_ms={r['inference_ms']:.3f}"
        )

    print("-" * 80)
    print(
        f"[BEST] {best_ckpt.name} -> "
        f"bbox mAP50-95={best_row['map_5095']:.4f}"
    )
    print(
        "[BEST FULL] "
        f"bbox mAP50-95={best_full['bbox_map_5095']:.4f} | "
        f"bbox mAP50={best_full['bbox_map50']:.4f} | "
        f"segm mAP50-95={best_full['segm_map_5095']:.4f} | "
        f"segm mAP50={best_full['segm_map50']:.4f}"
    )
    print("=" * 80)

    # -------------------------------------------------------------------------
    # 5) Save the bounding-box evaluation results for all checkpoints
    # -------------------------------------------------------------------------
    results_json = train_dir / "checkpoint_eval_bbox.json"

    serializable = [
        {
            "ckpt_name": r["ckpt_name"],
            "map_5095": r["map_5095"],
            "map50": r["map50"],
            "inference_ms": r["inference_ms"],
        }
        for r in results
    ]

    results_json.write_text(
        json.dumps(
            serializable,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # Remove temporary files generated during checkpoint evaluation.
    if (
        train_dir
        / "_tmp_pred.coco.json"
    ).exists():
        (
            train_dir
            / "_tmp_pred.coco.json"
        ).unlink()

    if (
        train_dir
        / "_tmp_pred_latency.csv"
    ).exists():
        (
            train_dir
            / "_tmp_pred_latency.csv"
        ).unlink()

    return best_ckpt, last_ckpt, results


def cleanup_checkpoints(
    weights_dir: Path,
    best_ckpt: Path,
    last_ckpt: Path,
) -> None:
    """
    Remove intermediate epoch checkpoints while preserving the checkpoint
    selected as the best model according to COCO evaluation.

    The following checkpoints are retained:

    - ``best.pt``
    - ``last.pt``
    - The ``epochX.pt`` checkpoint selected as the best model

    The ``best.pt`` alias is overwritten to ensure that it corresponds
    to the checkpoint selected through COCO evaluation.

    Args:
        weights_dir:
            Path to the checkpoint directory.
        best_ckpt:
            Path to the epoch checkpoint selected as the best model.
        last_ckpt:
            Path to the final training checkpoint.
    """
    weights_dir = Path(weights_dir)

    if not weights_dir.exists():
        raise FileNotFoundError(
            f"Weights directory not found: {weights_dir}"
        )

    if not best_ckpt.exists():
        raise FileNotFoundError(
            f"Best checkpoint not found: {best_ckpt}"
        )

    if not last_ckpt.exists():
        raise FileNotFoundError(
            f"Final checkpoint not found: {last_ckpt}"
        )

    for p in weights_dir.glob("epoch*.pt"):
        if p != best_ckpt:
            p.unlink()

    best_alias = weights_dir / "best.pt"
    shutil.copy2(
        best_ckpt,
        best_alias,
    )

    print(
        f"[CLEANUP] Retained {best_ckpt.name} and "
        f"{last_ckpt.name}; best.pt was updated"
    )