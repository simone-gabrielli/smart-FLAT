from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from typing import List, Optional, Tuple

import numpy as np


def parse_3d_xml(path: str) -> np.ndarray:
    """Parse a generic XML containing N 3D landmarks, with a lenient fallback.

    Supported patterns (flexible):
    - <dataset><landmarks><landmark id="0" x=".." y=".." z=".."/></landmarks></dataset>
      (XReal One format: id = 0-67 index, x right (m), y down (m), z front (m))
    - <landmarks3d><point idx="0" x=".." y=".." z=".."/></landmarks3d>
    - <points><point name="0" x=".." y=".." z=".."/></points>
    - Dlib-like with z: <image>...<box>...<part name="0" x=".." y=".." z=".."/></box></image>
    """
    try:
        tree = ET.parse(path)
        root = tree.getroot()
    except ET.ParseError:
        # Lenient fallback: self-close <landmark ...> or <point ...> or <part ...> that are missing '/>'
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
        fixed = re.sub(r"<\s*(landmark|point|part)(\s+[^>/]*?)>", r"<\1\2 />", text, flags=re.IGNORECASE)
        root = ET.fromstring(fixed)

    # Collect candidates from any supported tag
    entries: List[Tuple[int, float, float, float]] = []
    order_counter = 0

    def try_add(el):
        nonlocal order_counter
        if not isinstance(el.tag, str):
            return
        tag = el.tag.lower()
        if tag not in ("point", "part", "landmark"):
            return
        # Prefer explicit index/name
        idx_attr = el.get("idx") or el.get("index") or el.get("id") or el.get("name")
        try:
            idx = int(idx_attr) if idx_attr is not None and str(idx_attr).strip() != "" else order_counter
        except Exception:
            idx = order_counter
        try:
            x = float(el.get("x"))
            y = float(el.get("y"))
            z_attr = el.get("z")
            z = float(z_attr) if z_attr is not None else 0.0
        except Exception:
            return
        entries.append((idx, x, y, z))
        order_counter += 1

    # Walk the tree
    for el in root.iter():
        try_add(el)

    if not entries:
        raise ValueError(f"No 3D points found in XML: {path}")

    # Reindex so that row index equals landmark id when available
    # Filter out negative indices
    entries = [e for e in entries if e[0] is not None and int(e[0]) >= 0]
    if not entries:
        raise ValueError(f"No valid (non-negative) 3D point ids found in XML: {path}")
    max_idx = max(idx for (idx, _, _, _) in entries)
    size = int(max_idx) + 1
    pts = np.zeros((size, 3), dtype=np.float32)
    filled = np.zeros((size,), dtype=bool)
    for idx, x, y, z in entries:
        i = int(idx)
        pts[i, 0] = float(x)
        pts[i, 1] = float(y)
        pts[i, 2] = float(z)
        filled[i] = True
    # If some ids are missing, keep zeros there. Downstream code should only apply to missing
    # 2D landmarks when the 3D-projected index exists; zeros will still project, but UI logic
    # will avoid overwriting already confirmed points.
    return pts


def euler_degrees_to_matrix(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """Return rotation matrix R given intrinsic Y (yaw), X (pitch), Z (roll) in degrees.
    Composition: R = Rz(roll) @ Ry(yaw) @ Rx(pitch)
    """
    y = math.radians(yaw_deg)
    p = math.radians(pitch_deg)
    r = math.radians(roll_deg)

    cy, sy = math.cos(y), math.sin(y)
    cp, sp = math.cos(p), math.sin(p)
    cr, sr = math.cos(r), math.sin(r)

    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], dtype=np.float32)
    Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]], dtype=np.float32)
    R = Rz @ Ry @ Rx
    return R


def project_weak_perspective(
    pts3d: np.ndarray,
    yaw: float = 0.0,
    pitch: float = 0.0,
    roll: float = 0.0,
    scale: float = 1.0,
    tx: float = 0.0,
    ty: float = 0.0,
    center: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Project 3D points to 2D using a weak perspective model.
    Steps: center -> rotate (yaw/pitch/roll) -> take x,y -> scale -> translate.
    Returns array of shape (N, 2) in float32.
    """
    assert pts3d.ndim == 2 and pts3d.shape[1] == 3
    if center is None:
        center = pts3d.mean(axis=0, keepdims=True)
    X = pts3d.astype(np.float32) - center
    R = euler_degrees_to_matrix(yaw, pitch, roll)
    Xr = (R @ X.T).T
    pts2d = Xr[:, :2]  # take x,y
    pts2d = pts2d * float(scale)
    pts2d[:, 0] += float(tx)
    pts2d[:, 1] += float(ty)
    return pts2d.astype(np.float32)


def init_params_for_image(img_shape: Tuple[int, int, int], pts3d: np.ndarray) -> dict:
    """Heuristic initial transform: zero angles, scale to ~60% of min(H,W) based on model extent,
    and translate to image center.
    Returns dict with yaw,pitch,roll,scale,tx,ty and center.
    """
    h, w = img_shape[:2]
    center = pts3d.mean(axis=0, keepdims=True)
    extent = np.ptp(pts3d - center, axis=0)  # peak-to-peak
    span = float(max(extent[0], extent[1], 1e-6))
    target = 0.6 * min(h, w)
    scale = target / span
    tx = w * 0.5
    ty = h * 0.5
    return {
        "yaw": 0.0,
        "pitch": 0.0,
        "roll": 0.0,
        "scale": float(scale),
        "tx": float(tx),
        "ty": float(ty),
        "center": center.astype(np.float32),
    }
