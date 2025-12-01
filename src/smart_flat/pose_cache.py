from __future__ import annotations

import json
import os
from typing import Any, Dict, List


def _default_cache_path(out_path: str) -> str:
    base, ext = os.path.splitext(out_path)
    return base + "_poses.json"


def load_pose_cache(out_path: str) -> Dict[str, Any]:
    """Load an existing pose cache JSON if present, otherwise return an empty structure.

    The structure is:
    {
      "images": {
        "image_path": [ { ... face pose ... }, ... ]
      }
    }
    """

    cache_path = _default_cache_path(out_path)
    if not os.path.exists(cache_path):
        return {"images": {}}
    try:
        with open(cache_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict) or "images" not in data or not isinstance(data["images"], dict):
            return {"images": {}}
        return data
    except Exception:
        return {"images": {}}


def update_pose_cache(out_path: str, image_path: str, faces: List[Dict[str, Any]]) -> None:
    """Update the global pose cache for a given image with the provided faces.

    Each face dict may contain a "pose" field coming from the UI. We store only
    the pose information (if present) so that 3D projections can be regenerated
    later without re-annotating.
    """

    cache = load_pose_cache(out_path)
    images = cache.setdefault("images", {})

    pose_entries: List[Dict[str, Any]] = []
    for idx, face in enumerate(faces):
        pose = face.get("pose")
        if pose is None:
            continue
        entry = {
            "face_index": idx,
            "pose": pose,
        }
        pose_entries.append(entry)

    if pose_entries:
        images[image_path] = pose_entries

    cache_path = _default_cache_path(out_path)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)
