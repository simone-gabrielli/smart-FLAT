from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict, Any


@dataclass
class CocoKeypointsAnnotation:
    file: str
    image_id: int
    category_id: int
    box: Tuple[int, int, int, int]  # left, top, width, height
    parts: List[Tuple[int, int]]    # 68 (x,y)
    z: Optional[List[float]] = None


def _bbox_to_coco_xywh(box: Tuple[int, int, int, int]) -> Tuple[float, float, float, float]:
    left, top, width, height = box
    return float(left), float(top), float(width), float(height)


def _parts_to_coco_keypoints(parts: List[Tuple[int, int]]) -> List[float]:
    # COCO expects [x1,y1,v1,...] with v=2 (visible)
    out: List[float] = []
    for (x, y) in parts:
        out.extend([float(x), float(y), 2.0])
    return out


def write_coco(
    json_path: str,
    annotations: List[CocoKeypointsAnnotation],
    dataset_name: str = "smart-FLAT 68-point (3D)",
) -> None:
    """Write annotations to COCO-style keypoints JSON.

    Each `CocoKeypointsAnnotation` becomes one entry in `annotations` and its
    corresponding image is added to `images`. Images are deduplicated by path.
    """

    images: List[Dict[str, Any]] = []
    anns: List[Dict[str, Any]] = []
    image_id_map: Dict[str, int] = {}

    next_ann_id = 1

    # Build images and annotations
    for ann in annotations:
        if ann.file not in image_id_map:
            image_id_map[ann.file] = ann.image_id
            images.append(
                {
                    "id": ann.image_id,
                    "file_name": os.path.basename(ann.file),
                }
            )

        x, y, w, h = _bbox_to_coco_xywh(ann.box)
        area = float(w * h)
        keypoints = _parts_to_coco_keypoints(ann.parts)

        anns.append(
            {
                "id": next_ann_id,
                "image_id": ann.image_id,
                "category_id": ann.category_id,
                "bbox": [x, y, w, h],
                "area": area,
                "iscrowd": 0,
                "keypoints": keypoints,
                "num_keypoints": len(ann.parts),
            }
        )
        next_ann_id += 1

    categories = [
        {
            "id": 1,
            "name": "face",
            "supercategory": "person",
            "keypoints": [str(i) for i in range(len(annotations[0].parts))] if annotations else [],
            "skeleton": [],
        }
    ]

    coco: Dict[str, Any] = {
        "info": {
            "description": dataset_name,
        },
        "licenses": [],
        "images": images,
        "annotations": anns,
        "categories": categories,
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(coco, f, ensure_ascii=False, indent=2)
