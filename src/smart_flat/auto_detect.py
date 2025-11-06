from __future__ import annotations

from typing import List, Tuple, Sequence
import numpy as np


def _bbox_area(pts: np.ndarray) -> float:
    xs = pts[:, 0]
    ys = pts[:, 1]
    w = float(xs.max() - xs.min() + 1)
    h = float(ys.max() - ys.min() + 1)
    return max(0.0, w * h)


def detect_landmarks_3d(img_bgr: np.ndarray, max_faces: int = 10) -> List[Tuple[List[Tuple[int, int]], List[float]]]:
    """Detect landmarks using face_alignment 3D model.

    Returns a list of faces; for each face returns (xy_list, z_list):
      - xy_list: List[Tuple[int,int]] of length 68 with (x,y) pixel coords; eyebrows and eyes are placeholders (0,0)
      - z_list: List[float] of length 68 with z from face_alignment (0.0 for placeholders)

    Sorted by face area descending (in 2D). Requires `face-alignment` (THREE_D).
    """
    try:
        import face_alignment  # type: ignore
        import torch  # type: ignore
    except Exception as e:
        raise ImportError(
            "face-alignment is not installed. Install with: pip install face-alignment torch torchvision"
        ) from e

    # face_alignment expects RGB
    img_rgb = img_bgr[:, :, ::-1]

    # Initialize model (cache in function attribute to avoid reloading each time)
    if not hasattr(detect_landmarks_3d, "_fa"):
        device = "cuda" if getattr(torch, "cuda", None) and torch.cuda.is_available() else "cpu"
        detect_landmarks_3d._fa = face_alignment.FaceAlignment(  # type: ignore[attr-defined]
            face_alignment.LandmarksType.THREE_D,
            flip_input=False,
            device=device,
        )
    fa = detect_landmarks_3d._fa  # type: ignore[attr-defined]

    preds = fa.get_landmarks(img_rgb) or []
    faces: List[Tuple[List[Tuple[int, int]], List[float]]] = []
    H, W = img_bgr.shape[:2]

    # Sort by area desc and limit
    preds_sorted = sorted(preds, key=lambda p: _bbox_area(p), reverse=True)[:max_faces]
    # Build full 68 with placeholders for eyebrows (17–26) and eyes (36–47)
    empty_ranges = [(17, 26), (36, 47)]
    empty_set = {i for a, b in empty_ranges for i in range(a, b + 1)}
    for p in preds_sorted:
        if p.shape[0] != 68:
            continue
        pts68: List[Tuple[int, int]] = [(0, 0)] * 68
        z_list: List[float] = [0.0] * 68
        for i in range(68):
            if i in empty_set:
                # leave placeholder (0,0) and 0 depth
                z_list[i] = 0.0
                continue
            x, y, z = p[i]
            ix = int(round(float(x)))
            iy = int(round(float(y)))
            if ix < 0 or iy < 0 or ix >= W or iy >= H:
                ix = max(0, min(ix, W - 1))
                iy = max(0, min(iy, H - 1))
            pts68[i] = (ix, iy)
            try:
                z_list[i] = float(z)
            except Exception:
                z_list[i] = 0.0
        faces.append((pts68, z_list))
    return faces


def detect_landmarks(img_bgr: np.ndarray, max_faces: int = 10) -> List[List[Tuple[int, int]]]:
    """Legacy 2D-only wrapper for compatibility.

    Uses detect_landmarks_3d and discards depth values.
    """
    results = detect_landmarks_3d(img_bgr, max_faces=max_faces)
    return [xy for (xy, _z) in results]
