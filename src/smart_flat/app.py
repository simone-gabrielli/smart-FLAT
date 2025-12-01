from __future__ import annotations

import argparse
import os
from typing import List, Tuple

import cv2
import numpy as np

from . import image_io
from . import xml_writer
from . import coco_writer
from . import pose_cache
from . import features as F
from .ui import Annotator


def _bbox_from_points(pts: List[Tuple[int, int]], img_shape: Tuple[int, int, int], pad: int = 5) -> Tuple[int, int, int, int]:
    # Ignore placeholder points at (0,0) when computing bbox
    filtered = [(x, y) for (x, y) in pts if not (x == 0 and y == 0)]
    if not filtered:
        # fallback to entire image if no valid points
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


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Interactive 68-point landmarks labeller (dlib XML or COCO JSON)")
    parser.add_argument("--images", required=True, help="Folder with input images")
    parser.add_argument("--output", required=True, help="Output dataset path (default: COCO JSON, or XML if endswith .xml)")
    parser.add_argument("--start-index", type=int, default=0, help="Start from image index N")
    parser.add_argument("--window-scale", type=float, default=1.0, help="UI window scale (e.g., 0.8 for smaller)")
    parser.add_argument("--no-prewarm-detector", action="store_true", help="Skip loading the landmarks detector at startup")
    args = parser.parse_args(argv)

    img_folder = args.images
    out_path = args.output
    start_idx = max(0, args.start_index)

    if not os.path.isdir(img_folder):
        print(f"Images folder not found: {img_folder}")
        return 1

    files = image_io.list_images(img_folder)
    if not files:
        print("No images found. Supported: .jpg .jpeg .png .bmp")
        return 0

    # Default: pre-warm the auto-detector so first [D] is quick (can be skipped with --no-prewarm-detector)
    if not args.no_prewarm_detector:
        try:
            from .auto_detect import detect_landmarks
            _ = detect_landmarks(np.zeros((64, 64, 3), dtype=np.uint8))
            print("Detector pre-warmed")
        except ImportError:
            print("Detector pre-warm skipped: face-alignment not installed")

    # Detect format from extension (default: COCO JSON if not .xml)
    use_xml = out_path.lower().endswith(".xml")

    # Load existing annotations for resume (only for XML format)
    existing_paths = set()
    annotations_xml: List[xml_writer.Annotation] = []
    if use_xml:
        existing = xml_writer.read_dataset(out_path)
        existing_paths = set(existing.keys())
        for lst in existing.values():
            annotations_xml.extend(lst)

    annotator = Annotator(window_scale=args.window_scale)

    # For COCO, we track separate annotation objects
    annotations_coco: List[coco_writer.CocoKeypointsAnnotation] = []

    for idx, path in enumerate(files[start_idx:], start=start_idx):
        abspath = os.path.abspath(path)
        if use_xml and abspath in existing_paths:
            print(f"[{idx+1}/{len(files)}] Skipping already annotated: {path}")
            continue
        print(f"[{idx+1}/{len(files)}] Annotating: {path}")
        img = cv2.imread(path)
        if img is None:
            print(f"Warning: failed to read image: {path}")
            continue
        status, faces = annotator.annotate(img)
        if status == "quit":
            print("Exiting by user request. Progress saved so far.")
            break
        if status == "saved" and faces is not None and len(faces) > 0:
            # Add all faces for this image; faces are dicts with xy/z
            for face in faces:
                points = face.get("xy", [])
                z_list = face.get("z", None)
                if len(points) != F.total_points():
                    continue
                box = _bbox_from_points(points, img.shape)
                if use_xml:
                    annotations_xml.append(xml_writer.Annotation(file=path, box=box, parts=points, z=z_list))
                else:
                    annotations_coco.append(
                        coco_writer.CocoKeypointsAnnotation(
                            file=path,
                            image_id=idx + 1,
                            category_id=1,
                            box=box,
                            parts=points,
                            z=z_list,
                        )
                    )
            # Update pose cache for this image (if any poses were recorded)
            try:
                pose_cache.update_pose_cache(out_path, path, faces)
            except Exception as e:
                print(f"Warning: failed to update pose cache for {path}: {e}")
            # Write dataset with all annotations accumulated
            if use_xml:
                xml_writer.write_dataset(out_path, annotations_xml)
            else:
                coco_writer.write_coco(out_path, annotations_coco)
            print(f"Saved {len(faces)} face(s) for: {path}")
        else:
            print(f"Skipped (not saved) for image: {path}")

    # Final write to ensure file exists even if nothing new was added
    if use_xml:
        xml_writer.write_dataset(out_path, annotations_xml)
    else:
        coco_writer.write_coco(out_path, annotations_coco)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
