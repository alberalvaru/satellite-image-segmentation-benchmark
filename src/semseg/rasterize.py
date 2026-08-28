from pathlib import Path
import numpy as np
import cv2

def yolo_txt_to_class_mask(
    txt_path: Path,
    H: int,
    W: int,
    txt_to_semseg: dict[int, int],
    draw_order: tuple[int, ...] = (0, 1),  # Later classes overwrite earlier ones.
) -> np.ndarray:
    """
    Read normalized YOLO-seg polygons and generate a uint8 semantic mask.
    Class 0 is background; other IDs come from txt_to_semseg.
    """
    mask = np.zeros((H, W), dtype=np.uint8)
    if not txt_path.exists():
        return mask

    # per class grouping of polygons, to draw in the specified order
    polys_by_cls = {c: [] for c in draw_order}

    with txt_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 1 + 6:
                continue
            cls_txt = int(float(parts[0]))
            if cls_txt not in txt_to_semseg:
                continue

            coords = list(map(float, parts[1:]))
            pts = []
            for i in range(0, len(coords), 2):
                x = int(round(coords[i] * W))
                y = int(round(coords[i + 1] * H))
                x = 0 if x < 0 else (W - 1 if x >= W else x)
                y = 0 if y < 0 else (H - 1 if y >= H else y)
                pts.append((x, y))

            if len(pts) >= 3:
                polys_by_cls.setdefault(cls_txt, []).append(pts)

    for cls_txt in draw_order:
        sem_id = int(txt_to_semseg[cls_txt])
        for pts in polys_by_cls.get(cls_txt, []):
            pts_np = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
            cv2.fillPoly(mask, [pts_np], color=sem_id)

    return mask