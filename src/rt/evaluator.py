from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
from pycocotools import mask as mask_utils

from src.config.rt import RFDetrSegConfig

from src.utils.coco_eval import run_coco_eval_bbox, run_coco_eval_segm
from src.utils.paths import get_data_paths
from rfdetr import RFDETRSegMedium


# -----------------------------------------------------------------------------
# Helper functions
# -----------------------------------------------------------------------------

def _load_cfg_from_run_dir(run_dir: Path) -> RFDetrSegConfig:
    """
    Load the experiment configuration from the specified run directory.

    Args:
        run_dir:
            Path to the experiment run directory.

    Returns:
        Parsed RF-DETR segmentation configuration.
    """
    cfg_path = Path(run_dir) / "cfg.json"

    if not cfg_path.exists():
        raise FileNotFoundError(
            f"cfg.json was not found in {run_dir}"
        )

    cfg_dict = json.loads(
        cfg_path.read_text(encoding="utf-8")
    )

    return RFDetrSegConfig(**cfg_dict)


def _get_dataset_dir_from_run_dir(
    run_dir: Path,
) -> Path:
    """
    Resolve the derived RF-DETR dataset directory associated with
    an experiment run.

    Args:
        run_dir:
            Path to the experiment run directory.

    Returns:
        Path to the derived RF-DETR dataset.

    Raises:
        FileNotFoundError:
            If the derived dataset directory does not exist.
    """
    run_dir = Path(run_dir).resolve()
    project_root = run_dir.parents[2]
    dataset_dir = project_root / "data" / "derived" / "rt"

    if not dataset_dir.exists():
        raise FileNotFoundError(
            f"Derived RF-DETR dataset not found: {dataset_dir}. "
            "Verify that the training pipeline generated the dataset cache."
        )

    return dataset_dir


def _load_valid_manifest(
    dataset_dir: Path,
) -> tuple[list[dict[str, Any]], Path]:
    """
    Load the validation manifest from the COCO ground-truth file located at:

        dataset_dir / "valid" / "_annotations.coco.json"

    Args:
        dataset_dir:
            Root directory of the derived RF-DETR dataset.

    Returns:
        Tuple containing the ordered validation sample metadata and
        the path to the COCO ground-truth file.
    """
    dataset_dir = Path(dataset_dir)
    gt_json = dataset_dir / "valid" / "_annotations.coco.json"

    if not gt_json.exists():
        raise FileNotFoundError(
            f"Validation COCO ground-truth file not found: {gt_json}"
        )

    data = json.loads(
        gt_json.read_text(encoding="utf-8")
    )
    images = sorted(
        data.get("images", []),
        key=lambda x: int(x["id"]),
    )

    samples = []

    for im in images:
        file_name = im["file_name"]

        samples.append(
            {
                "image_id": int(im["id"]),
                "file_name": file_name,
                "image_path": dataset_dir / "valid" / file_name,
            }
        )

    return samples, gt_json


def _build_label_to_category_id(
    gt_json: Path,
) -> dict[int, int]:
    """
    Build the RF-DETR label-index to COCO category-ID mapping from
    the ground-truth annotations.

    The mapping follows the dataset builder convention:

    - RF-DETR predicts class indices in the range [0, K - 1].
    - The COCO ground truth uses contiguous category IDs in the
      range [1, K].

    Category IDs are assigned according to their ascending order in
    the COCO ground-truth file.

    Args:
        gt_json:
            Path to the COCO ground-truth annotation file.

    Returns:
        Mapping from model label indices to COCO category IDs.
    """
    data = json.loads(
        Path(gt_json).read_text(encoding="utf-8")
    )
    categories = sorted(
        data.get("categories", []),
        key=lambda c: int(c["id"]),
    )
    cat_ids = [
        int(c["id"])
        for c in categories
    ]

    return {
        label_idx: cat_id
        for label_idx, cat_id in enumerate(cat_ids)
    }


def _xyxy_to_xywh( box_xyxy: np.ndarray) -> list[float]:
    """
    Convert a bounding box from XYXY to XYWH format.
    """
    x1, y1, x2, y2 = [
        float(v)
        for v in box_xyxy
    ]

    return [
        x1,
        y1,
        max(0.0, x2 - x1),
        max(0.0, y2 - y1),
    ]


def _binary_mask_to_coco_rle(
    mask: np.ndarray,
) -> dict[str, Any]:
    """
    Convert a binary mask of shape [H, W] into a JSON-serializable
    COCO run-length encoding representation.

    Args:
        mask:
            Binary or binary-compatible mask of shape [H, W].

    Returns:
        JSON-serializable COCO RLE dictionary.
    """
    mask = (mask > 0).astype(np.uint8)
    rle = mask_utils.encode(
        np.asfortranarray(mask)
    )

    # pycocotools returns the "counts" field as bytes.
    # Convert it to UTF-8 text to support JSON serialization.
    rle["counts"] = rle["counts"].decode("utf-8")

    return rle


def _detections_to_coco_results(
    detections,
    image_id: int,
    *,
    label_to_category_id: dict[int, int],
    score_thr: float = 0.001,
    mask_thr: float = 0.5,
) -> list[dict[str, Any]]:
    """
    Convert RF-DETR segmentation detections into COCO result entries.

    Each retained prediction contains:

    - ``image_id``
    - ``category_id``
    - ``bbox`` in XYWH format
    - ``score``
    - ``segmentation`` encoded as COCO RLE

    Args:
        detections:
            RF-DETR predictions represented as a
            ``supervision.Detections`` object.
        image_id:
            COCO identifier of the corresponding image.
        label_to_category_id:
            Mapping from model label indices to COCO category IDs.
        score_thr:
            Minimum confidence score required to retain a prediction.
        mask_thr:
            Threshold used to binarize predicted masks.

    Returns:
        List of COCO-formatted prediction dictionaries.
    """
    results: list[dict[str, Any]] = []

    if detections is None:
        return results

    if (
        not hasattr(detections, "class_id")
        or detections.class_id is None
    ):
        return results

    if (
        not hasattr(detections, "confidence")
        or detections.confidence is None
    ):
        return results

    if (
        not hasattr(detections, "xyxy")
        or detections.xyxy is None
    ):
        return results

    if (
        not hasattr(detections, "mask")
        or detections.mask is None
    ):
        return results

    class_ids = np.asarray(detections.class_id)
    confidences = np.asarray(detections.confidence)
    boxes = np.asarray(detections.xyxy)
    masks = np.asarray(detections.mask)

    for cls_id, score, box_xyxy, mask in zip(
        class_ids,
        confidences,
        boxes,
        masks,
    ):
        cls_id = int(cls_id)
        score = float(score)

        if score < score_thr:
            continue

        if cls_id not in label_to_category_id:
            continue

        category_id = int(
            label_to_category_id[cls_id]
        )

        # Apply defensive mask binarization to ensure a valid COCO mask.
        mask_bin = (
            mask > mask_thr
        ).astype(np.uint8)

        if mask_bin.max() == 0:
            continue

        bbox_xywh = _xyxy_to_xywh(box_xyxy)

        if bbox_xywh[2] <= 0 or bbox_xywh[3] <= 0:
            continue

        segm_rle = _binary_mask_to_coco_rle(
            mask_bin
        )

        results.append(
            {
                "image_id": int(image_id),
                "category_id": category_id,
                "bbox": bbox_xywh,
                "score": score,
                "segmentation": segm_rle,
            }
        )

    return results


def _extract_state_dict_from_checkpoint(
    ckpt_obj: Any,
) -> dict[str, torch.Tensor]:
    """
    Extract a usable model state dictionary from an RF-DETR checkpoint.

    The following common checkpoint layouts are supported:

    - ``{"state_dict": ...}``
    - ``{"model": ...}``
    - A checkpoint object that is already a state dictionary

    Args:
        ckpt_obj:
            Deserialized checkpoint object.

    Returns:
        Extracted model state dictionary.

    Raises:
        ValueError:
            If no compatible state dictionary can be identified.
    """
    if isinstance(ckpt_obj, dict):
        if (
            "state_dict" in ckpt_obj
            and isinstance(ckpt_obj["state_dict"], dict)
        ):
            return ckpt_obj["state_dict"]

        if (
            "model" in ckpt_obj
            and isinstance(ckpt_obj["model"], dict)
        ):
            return ckpt_obj["model"]

        # Accept the checkpoint directly when all values are tensors,
        # indicating that the object is already a state dictionary.
        if all(
            isinstance(v, torch.Tensor)
            for v in ckpt_obj.values()
        ):
            return ckpt_obj

    raise ValueError(
        "Unable to extract a state dictionary from the RF-DETR checkpoint. "
        f"Received type: {type(ckpt_obj)} | "
        f"Keys: "
        f"{list(ckpt_obj.keys())[:20] if isinstance(ckpt_obj, dict) else 'N/A'}"
    )


def _strip_common_prefixes(
    state_dict: dict[str, torch.Tensor],
) -> list[dict[str, torch.Tensor]]:
    """
    Generate alternative state-dictionary layouts by removing common
    parameter-name prefixes.

    Args:
        state_dict:
            Original model state dictionary.

    Returns:
        List containing the original state dictionary and any generated
        prefix-stripped variants.
    """
    candidates = [state_dict]

    prefixes = [
        "model.",
        "module.",
        "net.",
    ]

    for prefix in prefixes:
        if any(
            k.startswith(prefix)
            for k in state_dict.keys()
        ):
            stripped = {
                (
                    k[len(prefix):]
                    if k.startswith(prefix)
                    else k
                ): v
                for k, v in state_dict.items()
            }
            candidates.append(stripped)

    # Also evaluate the nested "module.model." prefix used by some
    # distributed-training wrappers.
    if any(
        k.startswith("module.model.")
        for k in state_dict.keys()
    ):
        stripped = {
            k.replace("module.model.", "", 1): v
            for k, v in state_dict.items()
        }
        candidates.append(stripped)

    return candidates


def _load_checkpoint_into_model(
    model,
    checkpoint_path: Path,
    device: torch.device,
):
    """
    Load an RF-DETR checkpoint into an instantiated model.

    The function attempts strict loading with several common
    state-dictionary layouts. An informative error is raised if none
    of the layouts is compatible with the model.

    Args:
        model:
            Instantiated RF-DETR model or model wrapper.
        checkpoint_path:
            Path to the checkpoint file.
        device:
            Device on which the loaded model will be evaluated.

    Raises:
        FileNotFoundError:
            If the checkpoint file does not exist.
        RuntimeError:
            If no compatible state-dictionary layout can be loaded.
    """
    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    ckpt = torch.load(
        checkpoint_path,
        map_location="cpu",
    )
    state_dict = _extract_state_dict_from_checkpoint(
        ckpt
    )

    errors = []

    for candidate_sd in _strip_common_prefixes(
        state_dict
    ):
        try:
            model.model.load_state_dict(
                candidate_sd,
                strict=True,
            )
            model.model.to(device).eval()
            return
        except Exception as e:
            errors.append(str(e))

        # Some wrappers expose the underlying module directly rather
        # than through a "model" attribute.
        try:
            model.load_state_dict(
                candidate_sd,
                strict=True,
            )

            if hasattr(model, "to"):
                model.to(device)

            if hasattr(model, "eval"):
                model.eval()

            return
        except Exception as e:
            errors.append(str(e))

    raise RuntimeError(
        "Unable to load the checkpoint into the RF-DETR model.\n"
        f"Checkpoint: {checkpoint_path}\n"
        f"First state-dictionary keys: {list(state_dict.keys())[:20]}\n"
        f"Attempted loading errors:\n- "
        + "\n- ".join(errors[:10])
    )


# -----------------------------------------------------------------------------
# Main evaluation
# -----------------------------------------------------------------------------

@torch.no_grad()
def evaluate_rfdetr_best_checkpoint_full(
    run_dir: str | Path,
    checkpoint_path: str | Path | None = None,
    *,
    score_thr: float = 0.001,
    mask_thr: float = 0.5,
    verbose: bool = False,
) -> dict[str, Any]:
    """
    Evaluate the best RF-DETR segmentation checkpoint on the complete
    validation split using COCO bounding-box and segmentation metrics.

    The evaluation procedure:

    - Loads the experiment configuration.
    - Resolves the derived validation dataset.
    - Reconstructs the model from the saved configuration.
    - Runs inference over the complete validation split.
    - Converts detections to COCO result format.
    - Computes bounding-box and segmentation COCO metrics.
    - Records per-image inference latency.
    - Saves machine-readable and human-readable evaluation summaries.

    Args:
        run_dir:
            Path to the experiment run directory.
        checkpoint_path:
            Optional checkpoint path. Defaults to
            ``checkpoint_best_regular.pth`` inside ``run_dir``.
        score_thr:
            Minimum confidence score used for prediction and COCO export.
        mask_thr:
            Threshold used to binarize predicted masks.
        verbose:
            Whether to display detailed COCO evaluation output.

    Returns:
        Dictionary containing aggregate COCO metrics, per-class
        segmentation metrics, inference latency, sample counts, and
        output paths.
    """
    run_dir = Path(run_dir)

    cfg = _load_cfg_from_run_dir(run_dir)

    dataset_dir = _get_dataset_dir_from_run_dir(
        run_dir
    )

    if checkpoint_path is None:
        checkpoint_path = (
            run_dir / "checkpoint_best_regular.pth"
        )

    checkpoint_path = Path(checkpoint_path)

    device = torch.device(
        cfg.device
        if hasattr(cfg, "device")
        else (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )
    )

    # ------------------------------------------------------------
    # 1) Reconstruct the model and load the checkpoint
    # ------------------------------------------------------------

    # Import locally to avoid a circular dependency with src.rt.runner.
    from src.rt.runner import _build_model_from_cfg

    model = _build_model_from_cfg(
        cfg,
        pretrain_weights=str(checkpoint_path),
    )

    # ------------------------------------------------------------
    # 2) Load the validation manifest and COCO ground truth
    # ------------------------------------------------------------
    samples, gt_json = _load_valid_manifest(
        dataset_dir
    )
    label_to_category_id = (
        _build_label_to_category_id(gt_json)
    )

    # ------------------------------------------------------------
    # 3) Run full inference and generate COCO results
    # ------------------------------------------------------------
    pred_results: list[dict[str, Any]] = []
    latency_rows: list[dict[str, Any]] = []

    for sample in samples:
        image_id = int(sample["image_id"])
        image_path = Path(sample["image_path"])

        if not image_path.exists():
            raise FileNotFoundError(
                f"Validation image not found: {image_path}"
            )

        img_bgr = cv2.imread(
            str(image_path),
            cv2.IMREAD_COLOR,
        )

        if img_bgr is None:
            raise RuntimeError(
                f"Failed to read validation image: {image_path}"
            )

        img_rgb = cv2.cvtColor(
            img_bgr,
            cv2.COLOR_BGR2RGB,
        )

        t0 = time.perf_counter()
        detections = model.predict(
            img_rgb,
            threshold=score_thr,
        )
        latency_ms = (
            time.perf_counter() - t0
        ) * 1000.0

        latency_rows.append(
            {
                "image_id": image_id,
                "image_path": str(image_path),
                "inference_ms": float(latency_ms),
            }
        )

        pred_results.extend(
            _detections_to_coco_results(
                detections=detections,
                image_id=image_id,
                label_to_category_id=label_to_category_id,
                score_thr=score_thr,
                mask_thr=mask_thr,
            )
        )

    pred_json = run_dir / "best_pred.coco.json"
    pred_json.write_text(
        json.dumps(
            pred_results,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    latency_df = pd.DataFrame(latency_rows)
    latency_csv = run_dir / "best_pred_latency.csv"
    latency_df.to_csv(
        latency_csv,
        index=False,
        encoding="utf-8",
    )

    mean_inference_ms = (
        float(latency_df["inference_ms"].mean())
        if len(latency_df)
        else float("nan")
    )

    # ------------------------------------------------------------
    # 4) Run COCO bounding-box and segmentation evaluation
    # ------------------------------------------------------------
    bbox_stats = run_coco_eval_bbox(
        gt_json=gt_json,
        pred_json=pred_json,
        verbose=verbose,
    )
    segm_stats, segm_per_class = run_coco_eval_segm(
        gt_json=gt_json,
        pred_json=pred_json,
        return_per_class=True,
        verbose=verbose,
    )

    summary = {
        "ckpt_name": checkpoint_path.name,
        "bbox_map_5095": float(bbox_stats[0]),
        "bbox_map50": float(bbox_stats[1]),
        "bbox_map75": float(bbox_stats[2]),
        "segm_map_5095": float(segm_stats[0]),
        "segm_map50": float(segm_stats[1]),
        "segm_map75": float(segm_stats[2]),
        "segm_per_class": segm_per_class,
        "inference_ms": mean_inference_ms,
        "n_valid_images": len(samples),
        "n_predictions": len(pred_results),
        "gt_json": str(gt_json),
        "pred_json": str(pred_json),
    }

    out_json = (
        run_dir / "best_checkpoint_full_eval.json"
    )
    out_txt = (
        run_dir / "best_checkpoint_full_eval.txt"
    )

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
        "BEST CHECKPOINT - COMPLETE COCO EVALUATION (RF-DETR)",
        "=" * 80,
        f"checkpoint: {summary['ckpt_name']}",
        f"n_valid_images: {summary['n_valid_images']}",
        f"n_predictions: {summary['n_predictions']}",
        "",
        f"bbox mAP50-95: {summary['bbox_map_5095']:.6f}",
        f"bbox mAP50:    {summary['bbox_map50']:.6f}",
        f"bbox mAP75:    {summary['bbox_map75']:.6f}",
        "",
        f"segm mAP50-95: {summary['segm_map_5095']:.6f}",
        f"segm mAP50:    {summary['segm_map50']:.6f}",
        f"segm mAP75:    {summary['segm_map75']:.6f}",
        "",
        f"inference_ms:  {summary['inference_ms']:.6f}",
        "",
        "Segmentation metrics by class:",
    ]

    for cls_name, vals in summary[
        "segm_per_class"
    ].items():
        txt_lines.append(
            f"  - {cls_name}: "
            f"AP50-95={float(vals['ap_5095']):.6f} | "
            f"AP50={float(vals['ap50']):.6f}"
        )

    txt_lines.append("=" * 80)

    out_txt.write_text(
        "\n".join(txt_lines),
        encoding="utf-8",
    )

    print(
        "[OK] RF-DETR full evaluation saved to: "
        f"{out_json}"
    )
    print(
        f"[OK] bbox mAP50-95="
        f"{summary['bbox_map_5095']:.4f} | "
        f"segm mAP50-95="
        f"{summary['segm_map_5095']:.4f} | "
        f"inference_ms="
        f"{summary['inference_ms']:.3f}"
    )

    return summary


# Backwards-compatible alias retained for existing callers.
evaluate_rtdetr_best_checkpoint_full = (
    evaluate_rfdetr_best_checkpoint_full
)