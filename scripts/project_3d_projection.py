#!/usr/bin/env python3
"""
Simple 3D→2D projection demo.

Reads a 3D landmarks XML and an image, then projects the 3D points into the image plane.
Supports two models:
  - weak: weak-perspective (scale + tx,ty) after Euler rotation
  - pinhole: pinhole camera with intrinsics K and extrinsics (R,t)

Usage examples:
  # Weak perspective with defaults (auto-fit scale, center at image center)
  python scripts/project_3d_projection.py --xml path/to/model.xml --image path/to/image.jpg --model weak --out out.png

  # Pinhole projection with intrinsics and extrinsics
  python scripts/project_3d_projection.py --xml model.xml --image img.jpg --model pinhole \
      --fx 1000 --fy 1000 --cx 640 --cy 360 --yaw 0 --pitch 0 --roll 0 --tx3d 0 --ty3d 0 --tz3d 1.0 --out out.png

If required parameters are missing, the script will ask for them interactively.

XML formats supported (flexible):
- XReal One style:
  <dataset><landmarks>
    <landmark id="0" x="0" y="0" z="0"/>
    <landmark id="1" x="0.1" y="0" z="0"/>
  </landmarks></dataset>
- Generic:
  <points><point idx|name|id="0" x=".." y=".." z=".."/></points>
  <image>...<box>...<part name="0" x=".." y=".." z=".."/></box></image>

Axis conventions:
- 3D model units are meters with x to the right, y down, z forward (towards camera).
- Image coordinates are pixels with x right, y down.
"""

import argparse
import os
import sys
import xml.etree.ElementTree as ET
import re
from typing import List, Tuple, Optional

import cv2
import numpy as np


# ---------------- XML parsing ---------------- #

def _collect_points_from_root(root: ET.Element) -> np.ndarray:
    entries: List[Tuple[int, float, float, float]] = []
    order = 0

    def add_el(el: ET.Element):
        nonlocal order
        if not isinstance(el.tag, str):
            return
        tag = el.tag.lower()
        if tag not in ("landmark", "point", "part"):
            return
        # index id
        idx_attr = el.get("id") or el.get("idx") or el.get("index") or el.get("name")
        try:
            idx = int(float(idx_attr)) if idx_attr is not None and str(idx_attr).strip() != "" else order
        except Exception:
            idx = order
        # coordinates
        try:
            x = float(el.get("x"))
            y = float(el.get("y"))
        except Exception:
            return
        z_attr = el.get("z")
        z = float(z_attr) if z_attr is not None and str(z_attr).strip() != "" else 0.0
        entries.append((idx, float(x), float(y), float(z)))
        order += 1

    for el in root.iter():
        add_el(el)

    if not entries:
        raise ValueError("No 3D points found in XML root")

    entries.sort(key=lambda t: t[0])
    pts = np.array([[x, y, z] for (_, x, y, z) in entries], dtype=np.float32)
    return pts


def _parse_points_from_xml(xml_path: str) -> np.ndarray:
    """Parse XML strictly; on failure, attempt a loose fix for unclosed <landmark> tags."""
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        return _collect_points_from_root(root)
    except ET.ParseError as e:
        # Try a loose fix: if file has no closing </landmark>, auto self-close <landmark ...>
        with open(xml_path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
        text_lower = text.lower()
        if "</landmark>" not in text_lower:
            fixed = re.sub(r"<\s*landmark(\s+[^>/]*?)>", r"<landmark\1 />", text, flags=re.IGNORECASE)
            try:
                root = ET.fromstring(fixed)
                return _collect_points_from_root(root)
            except Exception:
                raise
        raise


# ---------------- Math helpers ---------------- #

def _deg2rad(d: float) -> float:
    return d * np.pi / 180.0


def euler_matrix(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """Yaw (Y), Pitch (X), Roll (Z) in degrees -> 3x3 rotation matrix.
    Composition: R = Rz(roll) @ Ry(yaw) @ Rx(pitch)
    """
    y = _deg2rad(yaw_deg)
    p = _deg2rad(pitch_deg)
    r = _deg2rad(roll_deg)
    cy, sy = np.cos(y), np.sin(y)
    cp, sp = np.cos(p), np.sin(p)
    cr, sr = np.cos(r), np.sin(r)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], dtype=np.float32)
    Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]], dtype=np.float32)
    R = Rz @ Ry @ Rx
    return R


def project_weak(pts3d: np.ndarray, img_shape: Tuple[int, int], *, yaw=0.0, pitch=0.0, roll=0.0,
                 scale=None, tx=None, ty=None, center=None) -> np.ndarray:
    h, w = img_shape
    if center is None:
        center = pts3d.mean(axis=0, keepdims=True)
    R = euler_matrix(yaw, pitch, roll)
    X = (pts3d - center) @ R.T
    if scale is None:
        # fit ~40% of min(H,W) horizontally
        span = max(1e-6, (X[:, 0].max() - X[:, 0].min()))
        scale = 0.4 * min(w, h) / span
    X2 = X[:, :2] * float(scale)
    if tx is None:
        tx = w * 0.5
    if ty is None:
        ty = h * 0.5
    X2[:, 0] += float(tx)
    X2[:, 1] += float(ty)
    return X2.astype(np.float32)


def project_pinhole(pts3d: np.ndarray, img_shape: Tuple[int, int], *, fx, fy, cx, cy,
                    yaw=0.0, pitch=0.0, roll=0.0, tx3d=0.0, ty3d=0.0, tz3d=1.0, center=None) -> np.ndarray:
    h, w = img_shape
    if center is None:
        center = pts3d.mean(axis=0, keepdims=True)
    R = euler_matrix(yaw, pitch, roll)
    # camera-space Xc = R @ (X - center) + t
    Xc = (pts3d - center) @ R.T
    Xc[:, 0] += float(tx3d)
    Xc[:, 1] += float(ty3d)
    Xc[:, 2] += float(tz3d)
    Z = Xc[:, 2:3]
    # avoid divide-by-zero
    Z = np.where(np.abs(Z) < 1e-6, 1e-6, Z)
    x = fx * (Xc[:, 0:1] / Z) + cx
    y = fy * (Xc[:, 1:2] / Z) + cy
    return np.hstack([x, y]).astype(np.float32)


# ---------------- Drawing ---------------- #

def draw_points(img: np.ndarray, pts2d: np.ndarray, radius: int = 2,
                color=(0, 255, 255), put_index=True) -> np.ndarray:
    canvas = img.copy()
    for i, (x, y) in enumerate(pts2d):
        xi, yi = int(round(float(x))), int(round(float(y)))
        cv2.circle(canvas, (xi, yi), radius, color, thickness=1, lineType=cv2.LINE_AA)
        if put_index:
            cv2.putText(canvas, str(i), (xi + 3, yi + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
    return canvas


# ---------------- Main ---------------- #

def main(argv=None):
    ap = argparse.ArgumentParser(description="Project 3D landmarks into image plane")
    ap.add_argument("--xml", required=True, help="Path to 3D landmarks XML")
    ap.add_argument("--image", required=True, help="Path to image")
    ap.add_argument("--out", required=True, help="Path to save overlay PNG")
    ap.add_argument("--model", choices=["weak", "pinhole"], default="weak", help="Projection model")

    # Shared pose params
    ap.add_argument("--yaw", type=float, default=0.0)
    ap.add_argument("--pitch", type=float, default=0.0)
    ap.add_argument("--roll", type=float, default=0.0)

    # Weak perspective
    ap.add_argument("--scale", type=float, default=None)
    ap.add_argument("--tx", type=float, default=None)
    ap.add_argument("--ty", type=float, default=None)

    # Pinhole intrinsics and extrinsics
    ap.add_argument("--fx", type=float, default=None)
    ap.add_argument("--fy", type=float, default=None)
    ap.add_argument("--cx", type=float, default=None)
    ap.add_argument("--cy", type=float, default=None)
    ap.add_argument("--tx3d", type=float, default=None)
    ap.add_argument("--ty3d", type=float, default=None)
    ap.add_argument("--tz3d", type=float, default=None)

    args = ap.parse_args(argv)

    # Load data
    if not os.path.isfile(args.xml):
        print(f"XML not found: {args.xml}", file=sys.stderr)
        return 2
    if not os.path.isfile(args.image):
        print(f"Image not found: {args.image}", file=sys.stderr)
        return 2

    pts3d = _parse_points_from_xml(args.xml)
    img = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if img is None:
        print(f"Failed to read image: {args.image}", file=sys.stderr)
        return 2
    h, w = img.shape[:2]

    # Interactive prompts for missing params when needed
    if args.model == "weak":
        yaw, pitch, roll = args.yaw, args.pitch, args.roll
        scale = args.scale
        tx, ty = args.tx, args.ty
        if scale is None:
            # default fit behavior implemented in project_weak
            pass
        if tx is None or ty is None:
            # center by default; no need to prompt
            pass
        pts2d = project_weak(pts3d, (h, w), yaw=yaw, pitch=pitch, roll=roll, scale=scale, tx=tx, ty=ty)
    else:  # pinhole
        def _ask_float(prompt: str, default: Optional[float]) -> float:
            if default is not None:
                return default
            try:
                s = input(f"{prompt}: ").strip()
                return float(s)
            except Exception:
                raise SystemExit(f"Missing required parameter: {prompt}")

        fx = _ask_float("fx (pixels)", args.fx)
        fy = _ask_float("fy (pixels)", args.fy)
        cx = _ask_float("cx (pixels)", args.cx if args.cx is not None else (w * 0.5))
        cy = _ask_float("cy (pixels)", args.cy if args.cy is not None else (h * 0.5))
        tx3d = _ask_float("tx3d (meters)", args.tx3d if args.tx3d is not None else 0.0)
        ty3d = _ask_float("ty3d (meters)", args.ty3d if args.ty3d is not None else 0.0)
        tz3d = _ask_float("tz3d (meters; positive forward)", args.tz3d if args.tz3d is not None else 1.0)
        pts2d = project_pinhole(
            pts3d, (h, w), fx=fx, fy=fy, cx=cx, cy=cy,
            yaw=args.yaw, pitch=args.pitch, roll=args.roll,
            tx3d=tx3d, ty3d=ty3d, tz3d=tz3d,
        )

    # Clip to image
    pts2d[:, 0] = np.clip(pts2d[:, 0], 0, w - 1)
    pts2d[:, 1] = np.clip(pts2d[:, 1], 0, h - 1)

    # Draw
    out = draw_points(img, pts2d, radius=2, color=(0, 255, 255), put_index=True)
    ok = cv2.imwrite(args.out, out)
    if not ok:
        print(f"Failed to save: {args.out}", file=sys.stderr)
        return 2

    print(f"Projected {len(pts2d)} points -> {args.out}")
    print("First 5 points (x,y):")
    for i in range(min(5, len(pts2d))):
        print(f"  {i}: {pts2d[i,0]:.1f}, {pts2d[i,1]:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
