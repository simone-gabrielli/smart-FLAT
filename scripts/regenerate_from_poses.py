#!/usr/bin/env python3
"""Regenerate annotations from pose cache.

Usage examples:

# Regenerate XML using stored model paths and poses
python scripts/regenerate_from_poses.py --dataset dataset.xml --out new_dataset.xml

# Regenerate using a single replacement model for all poses
python scripts/regenerate_from_poses.py --dataset dataset.xml --model new_glasses.xml --out new_dataset.xml

"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, List, Tuple, Optional

import numpy as np

from smart_flat import xml_writer, coco_writer
from smart_flat import pose_cache as _pose_cache
from smart_flat.three_d import parse_3d_xml, project_weak_perspective, euler_degrees_to_matrix


def _sanitize_for_json(obj):
    """Recursively convert numpy types and arrays to Python native types for JSON."""
    # numpy scalar
    try:
        import numpy as _np
    except Exception:
        _np = None

    if _np is not None and isinstance(obj, _np.generic):
        return obj.item()
    if _np is not None and isinstance(obj, (_np.ndarray,)):
        return [_sanitize_for_json(v) for v in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    # fallback for other types (int/float/str/bool/None)
    return obj
import cv2
import json


def _bbox_from_points(pts: List[Tuple[int, int]], img_shape: Tuple[int, int, int], pad: int = 5):
    filtered = [(x, y) for (x, y) in pts if not (x == 0 and y == 0)]
    if not filtered:
        h, w = img_shape[:2]
        return 0, 0, w, h
    xs = [p[0] for p in filtered]
    ys = [p[1] for p in filtered]
    minx, maxx = min(xs), max(xs)
    miny, maxy = min(ys), max(ys)
    h, w = img_shape[:2]
    left = max(0, minx - pad)
    top = max(0, miny - pad)
    right = min(w - 1, maxx + pad)
    bottom = min(h - 1, maxy + pad)
    width = max(1, right - left)
    height = max(1, bottom - top)
    return left, top, width, height


def _median_ratio(a: List[float], b: List[float]) -> Optional[float]:
    if not a or not b or len(a) != len(b):
        return None
    ratios = []
    for x, y in zip(a, b):
        if abs(x) > 1e-12:
            ratios.append(y / x)
    if not ratios:
        return None
    ratios.sort()
    return float(ratios[len(ratios) // 2])


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, help="Original dataset XML used when annotating (used to find existing z and default poses file)")
    p.add_argument("--poses", help="Pose cache JSON (defaults to dataset_poses.json next to --dataset)")
    p.add_argument("--model", help="Optional replacement 3D model XML to use for all poses")
    p.add_argument("--out", required=True, help="Output dataset path (.xml for dlib XML, otherwise COCO JSON)")
    p.add_argument("--overlay-count", type=int, default=3, help="Save up to N overlay images showing reprojection (default 3)")
    p.add_argument("--overlay-dir", help="Directory to write overlay images (defaults to <out>_overlays)")
    args = p.parse_args(argv)

    dataset_path = args.dataset
    if not os.path.exists(dataset_path):
        print("Dataset XML not found:", dataset_path, file=sys.stderr)
        return 2

    poses_path = args.poses if args.poses else os.path.splitext(dataset_path)[0] + "_poses.json"
    # load the cache (pose_cache helper expects an out_path; support explicit poses file)
    if args.poses and os.path.exists(poses_path):
        with open(poses_path, "r", encoding="utf-8") as f:
            cache = json.load(f)
    else:
        cache = _pose_cache.load_pose_cache(os.path.splitext(dataset_path)[0] + ".dummy")

    images_map: Dict[str, List[Dict]] = cache.get("images", {})
    if not images_map:
        print("No poses found in cache:", poses_path)
        return 1

    # Load original annotations to reuse existing z when available
    existing = xml_writer.read_dataset(dataset_path)

    annotations = []
    overlay_count = max(0, int(args.overlay_count))
    overlays_saved = 0
    overlays_dir = args.overlay_dir if args.overlay_dir else os.path.splitext(args.out)[0] + "_overlays"
    if overlay_count > 0:
        os.makedirs(overlays_dir, exist_ok=True)

    for img_path, face_entries in images_map.items():
        # Match xml_writer.read_dataset: normalize to absolute path
        norm_img_path = os.path.abspath(img_path)

        # face_entries: list of {face_index, pose}
        # Determine image absolute path: if img_path is relative, try relative to cwd
        img_abs = None
        if os.path.isabs(img_path) and os.path.exists(img_path):
            img_abs = img_path
        else:
            cand = os.path.join(os.getcwd(), img_path)
            if os.path.exists(cand):
                img_abs = cand
            else:
                # try relative to dataset location
                ds_dir = os.path.dirname(os.path.abspath(dataset_path))
                cand2 = os.path.join(ds_dir, img_path)
                if os.path.exists(cand2):
                    img_abs = cand2
        # Create placeholder image shape (we'll load image if available)
        img_shape = (480, 640, 3)
        img = None
        if img_abs and os.path.exists(img_abs):
            img = cv2.imread(img_abs)
            if img is not None:
                img_shape = img.shape

        for fe in face_entries:
            pose = fe.get("pose")
            if pose is None:
                continue
            model_xml = args.model if args.model else pose.get("model_xml")
            if not model_xml or not os.path.exists(model_xml):
                print(f"Warning: model xml not found for image {img_path}, skipping face", file=sys.stderr)
                continue
            pts3 = parse_3d_xml(model_xml)
            if pts3 is None or pts3.shape[0] == 0:
                print(f"Warning: failed parsing model {model_xml}", file=sys.stderr)
                continue
            params = dict(
                yaw=float(pose.get("yaw", 0.0)),
                pitch=float(pose.get("pitch", 0.0)),
                roll=float(pose.get("roll", 0.0)),
                scale=float(pose.get("scale", 1.0)),
                tx=float(pose.get("tx", 0.0)),
                ty=float(pose.get("ty", 0.0)),
                center=np.array(pose.get("center", pts3.mean(axis=0).tolist()), dtype=np.float32),
            )

            pts2 = project_weak_perspective(
                pts3,
                yaw=params["yaw"],
                pitch=params["pitch"],
                roll=params["roll"],
                scale=params["scale"],
                tx=params["tx"],
                ty=params["ty"],
                center=params.get("center"),
            )
            # clip using actual image shape
            h, w = img_shape[:2]
            pts2[:, 0] = np.clip(pts2[:, 0], 0, max(0, w - 1))
            pts2[:, 1] = np.clip(pts2[:, 1], 0, max(0, h - 1))

            # Prepare mapping and reference annotation: we will start from
            # the original 2D/3D points and only overwrite the mapped ones.
            mapping = pose.get("mapping", [])
            # Look up original annotation(s) for this image
            existing_anns = existing.get(norm_img_path, [])
            if not existing_anns:
                print(f"Warning: no existing annotation found for image {img_path}, skipping", file=sys.stderr)
                continue
            # Determine which face this is
            fi = int(fe.get("face_index", 0))
            if 0 <= fi < len(existing_anns):
                ref = existing_anns[fi]
            else:
                ref = existing_anns[0]

            # Start from original parts and z; we will overwrite only mapped indices
            parts = list(ref.parts)
            if ref.z is not None:
                z_list = list(ref.z)
            else:
                z_list = [0.0] * 68

            # Compute projected z
            R = euler_degrees_to_matrix(params["yaw"], params["pitch"], params["roll"]) if hasattr(sys.modules.get('smart_flat.three_d'), 'euler_degrees_to_matrix') else None
            center = params.get("center")
            X = pts3.astype(np.float32) - (center.reshape(1, 3) if center is not None else pts3.mean(axis=0, keepdims=True))
            if R is not None:
                Xr = (R @ X.T).T
                z_proj = (Xr[:, 2].astype(np.float32) * float(params["scale"]))
            else:
                z_proj = np.zeros((pts3.shape[0],), dtype=np.float32)

            # Try to align z_proj to existing z if available in original dataset
            ref_z = ref.z if ref.z is not None else None

            if ref_z is not None:
                # use mapping to collect paired samples
                x_list = []
                y_list = []
                for fa_idx, mo_idx in mapping:
                    if 0 <= fa_idx < len(ref_z) and 0 <= mo_idx < len(z_proj):
                        if abs(ref_z[fa_idx]) > 1e-9:
                            x_list.append(float(z_proj[mo_idx]))
                            y_list.append(float(ref_z[fa_idx]))
                if not x_list:
                    # try index-wise as a fallback
                    nmin = min(len(ref_z), len(z_proj), 68)
                    for i in range(nmin):
                        if abs(ref_z[i]) > 1e-9:
                            x_list.append(float(z_proj[i]))
                            y_list.append(float(ref_z[i]))
                if x_list:
                    import numpy as _np
                    sgn = float(_np.dot(_np.array(x_list), _np.array(y_list)))
                    if sgn < 0:
                        z_proj = -z_proj
                    if len(x_list) >= 2:
                        x = _np.array(x_list, dtype=_np.float32)
                        y = _np.array(y_list, dtype=_np.float32)
                        A = _np.stack([x, _np.ones_like(x)], axis=1)
                        sol, *_ = _np.linalg.lstsq(A, y, rcond=None)
                        a = float(sol[0]); b = float(sol[1])
                        z_proj = a * z_proj + b
                    else:
                        if abs(x_list[0]) > 1e-9:
                            a = float(y_list[0] / x_list[0])
                            z_proj = a * z_proj

            # Overwrite z for mapped indices only
            for fa_idx, mo_idx in mapping:
                if 0 <= fa_idx < 68 and 0 <= mo_idx < len(z_proj):
                    z_list[fa_idx] = float(z_proj[mo_idx])

            # Keep original bbox from reference annotation
            box = ref.box
            annotations.append(
                xml_writer.Annotation(file=img_path, box=box, parts=parts, z=z_list)
            )

            # Save overlay image(s) if requested and we still need more
            if overlay_count > 0 and overlays_saved < overlay_count:
                # prepare canvas
                if img is None:
                    canvas = np.zeros((img_shape[0], img_shape[1], 3), dtype=np.uint8)
                else:
                    canvas = img.copy()

                # draw reprojected model points (yellow)
                proj_xy = [(float(px), float(py)) for px, py in pts2[:, :2]]
                for (x, y) in [(int(round(px)), int(round(py))) for px, py in proj_xy]:
                    cv2.circle(canvas, (int(x), int(y)), 2, (0, 255, 255), thickness=-1)

                # draw mapped keypoints (green) using parts array
                for (x, y) in parts:
                    if x == 0 and y == 0:
                        continue
                    cv2.circle(canvas, (int(x), int(y)), 3, (0, 255, 0), thickness=1)

                # draw original annotated points if available (red)
                ref_anns = existing.get(img_path, [])
                if ref_anns:
                    ref0 = ref_anns[0]
                    for (x, y) in ref0.parts:
                        if x == 0 and y == 0:
                            continue
                        cv2.circle(canvas, (int(x), int(y)), 2, (0, 0, 255), thickness=-1)

                base = os.path.splitext(os.path.basename(img_path))[0]
                outname = f"{base}_face{fe.get('face_index', 0)}_overlay.png"
                outpath = os.path.join(overlays_dir, outname)
                cv2.imwrite(outpath, canvas)
                # also save debug JSON with projection stats for this overlay
                stats = {
                    "image": img_path,
                    "face_index": fe.get("face_index", 0),
                    "proj_x_min": float(np.min(pts2[:, 0])) if pts2.size else None,
                    "proj_x_max": float(np.max(pts2[:, 0])) if pts2.size else None,
                    "proj_y_min": float(np.min(pts2[:, 1])) if pts2.size else None,
                    "proj_y_max": float(np.max(pts2[:, 1])) if pts2.size else None,
                    "proj_x_mean": float(np.mean(pts2[:, 0])) if pts2.size else None,
                    "proj_y_mean": float(np.mean(pts2[:, 1])) if pts2.size else None,
                    "params": _sanitize_for_json(params),
                }
                dbgname = f"{base}_face{fe.get('face_index', 0)}_overlay.json"
                dbgpath = os.path.join(overlays_dir, dbgname)
                with open(dbgpath, "w", encoding="utf-8") as _f:
                    json.dump(stats, _f, indent=2, ensure_ascii=False)
                overlays_saved += 1

    # write out dataset
    out_path = args.out
    if out_path.lower().endswith('.xml'):
        xml_writer.write_dataset(out_path, annotations)
        print('Wrote', out_path)
    else:
        # convert to coco keypoints annotations
        coco_anns = []
        for i, ann in enumerate(annotations):
            coco_anns.append(coco_writer.CocoKeypointsAnnotation(file=ann.file, image_id=i + 1, category_id=1, box=ann.box, parts=ann.parts, z=ann.z))
        coco_writer.write_coco(out_path, coco_anns)
        print('Wrote', out_path)


if __name__ == '__main__':
    raise SystemExit(main())
