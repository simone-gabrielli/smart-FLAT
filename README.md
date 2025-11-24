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

# Run as module
python -m smart_flat --images "C:\\path\\to\\images" --output dataset.xml

# Or use the console script after install (optional)
python -m pip install -e .
smart-flat --images "C:\\path\\to\\images" --output dataset.xml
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