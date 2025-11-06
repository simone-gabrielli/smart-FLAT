from __future__ import annotations

from typing import List, Tuple
import numpy as np


def _bbox_area(pts: np.ndarray) -> float:
    xs = pts[:, 0]
    ys = pts[:, 1]
    w = float(xs.max() - xs.min() + 1)
    h = float(ys.max() - ys.min() + 1)
    return max(0.0, w * h)


def detect_landmarks(img_bgr: np.ndarray, max_faces: int = 10) -> List[List[Tuple[int, int]]]:
    """Detect landmarks for faces using face_alignment and return 68 points per face.

    Eyes (36–47) and eyebrows (17–26) are left as placeholders (0, 0) so the user can
    refine them manually. All other indices are filled from the detector output.
    Returns faces sorted by area desc.
    Requires the `face-alignment` package and its dependencies (torch). If not installed,
    raises ImportError.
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
    if not hasattr(detect_landmarks, "_fa"):
        device = "cuda" if getattr(torch, "cuda", None) and torch.cuda.is_available() else "cpu"
        detect_landmarks._fa = face_alignment.FaceAlignment(  # type: ignore[attr-defined]
            face_alignment.LandmarksType.THREE_D,
            flip_input=False,
            device=device,
        )
    fa = detect_landmarks._fa  # type: ignore[attr-defined]

    preds = fa.get_landmarks(img_rgb) or []
    faces = []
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
        for i in range(68):
            if i in empty_set:
                # leave placeholder (0,0)
                continue
            x, y, z = p[i]
            ix = int(round(float(x)))
            iy = int(round(float(y)))
            if ix < 0 or iy < 0 or ix >= W or iy >= H:
                ix = max(0, min(ix, W - 1))
                iy = max(0, min(iy, H - 1))
            pts68[i] = (ix, iy)
        faces.append(pts68)
    return faces
