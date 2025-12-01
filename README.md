# smart-FLAT: Smart Face Landmarks Annotation Tool (dlib 68-point)

Interactive annotator to label 68 facial landmarks following the dlib model. It iterates images in a folder, collects points subset-by-subset (jaw, eyebrows, nose, eyes, mouth), allows drag-and-drop edits, supports optional auto-detection, and writes a dlib-compatible dataset XML.

## Key features
- Multiple faces per image: commit one face with Enter, then continue; press Enter again (with no current points) to finish the image.
- Enforces subset order and counts (68 total):
  - Jaw (0–16): 17 points
  - Right eyebrow (17–21): 5
  - Left eyebrow (22–26): 5
  - Nose (27–35): 9
  - Right eye (36–41): 6
  - Left eye (42–47): 6
  - Mouth (48–67): 20
- Click to add points, drag to move existing points.
- Space: next subset (only when current subset is complete).
- Backspace: previous subset.
- Enter: save current image (only when 68 points collected).
- Esc: exit early; progress so far remains saved.
- Resumes from an existing XML (skips already-labelled images).

## Quickstart (Windows PowerShell)

```
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Run as module, default COCO JSON output
python -m smart_flat --images "C:\\path\\to\\images" --output dataset.json

# Or use the console script after install (optional)
python -m pip install -e .
smart-flat --images "C:\\path\\to\\images" --output dataset.json

"--output" controls the format:
- If the path ends with ".xml", a dlib-style XML dataset is written (backwards compatible with the original tool).
- For any other extension (e.g. ".json"), a COCO-style keypoints JSON is written (default).
```

## UI controls
- Left click: add a point for the current subset (until the subset limit is reached)
- Middle-click drag: move an existing point (grab within ~8px). Right-click drag also works as an alternative.
- Z: undo last action (add/drag/trim/commit)
- Space: advance to next subset when the current subset is complete
- Backspace: go back to previous subset
- Enter: commit current face when 68 points are collected; with no current points and at least one face committed, finish the image and save; then move to the next image
- Esc: exit the tool; the XML is preserved with images already annotated

### Auto-detect landmarks (optional)
- Press D to auto-detect 68 landmarks for the current image using a state-of-the-art model (face_alignment). Press D repeatedly to cycle through detected faces.
- Installation (optional):

```
pip install face-alignment torch torchvision
```

If not installed, pressing D will print an instruction message in the console.

The detector is pre-warmed by default at startup so the first D is fast. To disable pre-warm:

```
python -m smart_flat --images "C:\\path\\to\\images" --output dataset.xml --no-prewarm-detector
```

The first iteration of face_alignment may take some seconds.

## Notes
- The bounding box is computed from the 68 points with a small padding and clipped to image boundaries.
- Images are processed in natural filename order; supported extensions: .jpg, .jpeg, .png, .bmp
- Re-running with the same `--output` will resume and skip already-labelled images.

## 3D projection and depth (advanced)
The tool can optionally project a 3D landmarks model and commit depth per landmark in the output XML.

- Press P to load a 3D landmarks XML (or reuse the last one), then adjust pose/scale/translation:
  - Mouse left-drag: rotate (hold Shift to roll)
  - Mouse middle-drag: translate
  - +/-: scale
  - M: enter correspondences mapping (fa_idx:model_idx, comma-separated)
  - Enter: confirm projection (fills 2D where missing and commits depth z for all points)
  - Esc: cancel projection
  - V: toggle verbose debug output

Scale and pose can be auto-fitted using n≥3 correspondences you enter with M; the projection auto-aligns using a coordinate-descent refinement.

Depth z from the projection is automatically calibrated to the auto-detected depth (when available) via a robust linear fit with sign alignment.

## Pose cache & regeneration
When you confirm a 3D projection the annotator now saves a compact pose record for that face. All poses for the dataset are collected in a single JSON cache file next to your output dataset:

- If your dataset is `dataset.xml` or `dataset.json`, the pose cache will be `dataset_poses.json`.

What the cache contains (one file for all images):

- `images`: mapping from image path -> list of face entries
- Each face entry contains:
  - `face_index`: the index of the face in the image (0-based)
  - `pose`: object with the parameters used to place the 3D model on the image:
    - `yaw`, `pitch`, `roll` (degrees)
    - `scale` (units matching the weak-perspective projection)
    - `tx`, `ty` (pixel translation)
    - `center` (3D model center used for projection)
    - `model_xml` (path to the 3D landmarks XML used when the pose was created)
    - `mapping` (list of `[fa_idx, model_idx]` pairs used to align model points to face-alignment indices)

Notes:

- The annotator still stores per-landmark depth `z` values inside the main annotations (XML or COCO). The pose cache stores the geometric transform that produced those `z` values so they can be recomputed for a different model.
- The cache is intentionally compact (poses + mapping + model reference) so you can reproject a replacement glasses model without redoing manual annotation.

Regenerating annotations from the pose cache

A helper script `scripts/regenerate_from_poses.py` is included to rebuild annotations from the cache. Typical usage:

```powershell
# Regenerate XML using stored model paths and poses
python scripts/regenerate_from_poses.py --dataset dataset.xml --out regenerated.xml

# Regenerate using a single replacement model for all poses
python scripts/regenerate_from_poses.py --dataset dataset.xml --model new_glasses.xml --out regenerated.xml
```

Behavior of the regeneration script:

- Reads `dataset_poses.json` (next to the dataset) unless you pass `--poses` explicitly.
- For each cached pose it projects the referenced model (or the `--model` you pass) using the stored yaw/pitch/roll/scale/tx/ty/center and `mapping` to reconstruct 2D keypoints.
- It attempts to recover depth (`z`) by projecting the model's 3D points and aligning them to any existing `z` in the original dataset (sign alignment + linear fit), so the regenerated dataset will contain sensible per-landmark depth values when possible.
- Writes output to `--out` (if `.xml` a dlib-style XML is written; otherwise a COCO JSON is written).

If you want exact bboxes based on real image sizes, run the script from the same working directory you used during annotation (so stored image paths resolve), or modify the script to load each image and compute a precise bounding box.