from __future__ import annotations

import cv2
import numpy as np
from typing import List, Optional, Tuple

from . import features as F


class Annotator:
    def __init__(self, window_scale: float = 1.0):
        self.window_name = "smart-FLAT"
        self.window_scale = max(0.2, min(window_scale, 3.0))
        self.display_img = None  # type: Optional[np.ndarray]
        self.orig_img = None     # type: Optional[np.ndarray]
        self.points: List[Tuple[int, int]] = []
        self.faces: List[List[Tuple[int, int]]] = []
        self._history: List[Tuple[List[Tuple[int, int]], List[List[Tuple[int, int]]]]] = []
        self.drag_index: Optional[int] = None
        self._r_drag: bool = False
        self._m_drag: bool = False
        self._detected_faces: List[List[Tuple[int, int]]] = []
        self._det_idx: int = -1
        self._window_created: bool = False
        self.radius = 4

    # --- Helpers for handling placeholders and subset progress ---
    @staticmethod
    def _is_placeholder(pt: Tuple[int, int]) -> bool:
        return pt[0] == 0 and pt[1] == 0

    def _get_point(self, i: int) -> Tuple[int, int]:
        if i < len(self.points):
            return self.points[i]
        return (0, 0)

    def _set_point(self, i: int, x: int, y: int) -> None:
        # Ensure list is long enough and set value
        if i < len(self.points):
            self.points[i] = (x, y)
        elif i == len(self.points):
            self.points.append((x, y))
        else:
            # extend with placeholders up to i-1
            missing = i - len(self.points)
            if missing > 0:
                self.points.extend([(0, 0)] * missing)
            self.points.append((x, y))

    def _subset_indices(self, subset: F.FeatureSubset) -> range:
        return range(subset.start_index, subset.end_index + 1)

    def _is_index_filled(self, i: int) -> bool:
        return i < len(self.points) and not self._is_placeholder(self.points[i])

    def _subset_filled_count(self, subset: F.FeatureSubset) -> int:
        return sum(1 for i in self._subset_indices(subset) if self._is_index_filled(i))

    def _subset_is_complete(self, subset: F.FeatureSubset) -> bool:
        return self._subset_filled_count(subset) == subset.count

    def _create_window_if_needed(self) -> None:
        if not self._window_created:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            self._window_created = True

    def _is_fullscreen(self) -> bool:
        try:
            prop = cv2.getWindowProperty(self.window_name, cv2.WND_PROP_FULLSCREEN)
            return prop is not None and prop > 0.5
        except cv2.error:
            return False

    def _to_disp(self, x: int, y: int) -> Tuple[int, int]:
        s = self.window_scale
        return int(round(x * s)), int(round(y * s))

    def _to_orig(self, x: int, y: int) -> Tuple[int, int]:
        s = self.window_scale
        return int(round(x / s)), int(round(y / s))

    def _current_subset_index(self) -> int:
        # Prefer the first subset with any missing (placeholder or beyond current length)
        for idx, s in enumerate(F.FEATURES):
            for i in self._subset_indices(s):
                if not self._is_index_filled(i):
                    return idx
        # All filled; default to last subset
        return len(F.FEATURES) - 1

    def _current_subset(self) -> F.FeatureSubset:
        return F.FEATURES[self._current_subset_index()]

    def _subset_complete(self, subset_idx: int) -> bool:
        s = F.FEATURES[subset_idx]
        return self._subset_is_complete(s)

    def _can_add_point(self) -> bool:
        s = self._current_subset()
        # Add allowed if there's any missing in current subset or we still haven't reached total length
        has_missing_in_subset = not self._subset_is_complete(s)
        not_full_length = len(self.points) < F.total_points()
        return has_missing_in_subset or not_full_length

    def _nearest_point(self, x: int, y: int, thresh: int = 8) -> Optional[int]:
        best_idx = None
        best_d2 = thresh * thresh
        for i, (px, py) in enumerate(self.points):
            dx, dy = px - x, py - y
            d2 = dx * dx + dy * dy
            if d2 <= best_d2:
                best_d2 = d2
                best_idx = i
        return best_idx

    def _push_history(self) -> None:
        # Deep copy points and faces
        self._history.append((self.points[:], [f[:] for f in self.faces]))

    def _undo(self) -> None:
        if self._history:
            pts, faces = self._history.pop()
            self.points = pts
            self.faces = faces

    def _draw(self) -> np.ndarray:
        assert self.orig_img is not None
        canvas = self.orig_img.copy()

        # Draw points with per-subset color and index labels
        for i, (x, y) in enumerate(self.points):
            # Skip placeholder points (0,0) used for eyes/eyebrows when auto-detected
            if self._is_placeholder((x, y)):
                continue
            s = F.subset_for_global_index(i)
            color = s.color_bgr
            cv2.circle(canvas, (x, y), self.radius, color, thickness=-1, lineType=cv2.LINE_AA)
            cv2.putText(canvas, str(i), (x + 4, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)

        # Status overlay
        subset_idx = self._current_subset_index()
        subset = F.FEATURES[subset_idx]
        within = self._subset_filled_count(subset)
        status = f"Feature: {subset.name} ({within}/{subset.count})  Total: {len(self.points)}/{F.total_points()}  Faces: {len(self.faces)}"
        help1 = "[L-Click] add  [Middle-Drag] move (Right-Drag alt)  [D] auto-detect  [Z] undo  [Space] next  [Backspace] prev  [Enter] commit/finish  [Esc] quit"
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (overlay.shape[1], 40), (0, 0, 0), -1)
        alpha = 0.5
        canvas = cv2.addWeighted(overlay, alpha, canvas, 1 - alpha, 0)
        cv2.putText(canvas, status, (10, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, help1, (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)

        if self.window_scale != 1.0:
            canvas = cv2.resize(canvas, None, fx=self.window_scale, fy=self.window_scale, interpolation=cv2.INTER_LINEAR)
        return canvas

    def _mouse_cb(self, event, x, y, flags, param):
        if self.orig_img is None:
            return
        ox, oy = self._to_orig(x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            # Left-click: fill the next missing point within the current subset; if none, append next
            if self._can_add_point():
                self._push_history()
                subset = self._current_subset()
                # Find first missing index in this subset
                target_idx = None
                for i in self._subset_indices(subset):
                    if not self._is_index_filled(i):
                        target_idx = i
                        break
                if target_idx is None:
                    # No missing in subset: append if not full
                    if len(self.points) < F.total_points():
                        self.points.append((ox, oy))
                else:
                    self._set_point(target_idx, ox, oy)
        elif event == cv2.EVENT_RBUTTONDOWN:
            # Start drag if right-click near an existing point
            idx = self._nearest_point(ox, oy)
            if idx is not None:
                self._push_history()
                self.drag_index = idx
                self._r_drag = True
        elif event == cv2.EVENT_MBUTTONDOWN:
            # Start drag if middle-click near an existing point (preferred)
            idx = self._nearest_point(ox, oy)
            if idx is not None:
                self._push_history()
                self.drag_index = idx
                self._m_drag = True
        elif event == cv2.EVENT_MOUSEMOVE:
            # Drag when we have an active drag (right or middle)
            if self.drag_index is not None and (self._r_drag or self._m_drag):
                # Constrain within image bounds
                h, w = self.orig_img.shape[:2]
                nx = max(0, min(ox, w - 1))
                ny = max(0, min(oy, h - 1))
                self.points[self.drag_index] = (nx, ny)
        elif event == cv2.EVENT_RBUTTONUP:
            self.drag_index = None
            self._r_drag = False
        elif event == cv2.EVENT_MBUTTONUP:
            self.drag_index = None
            self._m_drag = False

    def annotate(self, img: np.ndarray) -> Tuple[str, Optional[List[List[Tuple[int, int]]]]]:
        """Run interactive annotation on the given image array.

        Returns (status, faces) where:
          - 'saved' and faces is a list of 68-point lists (one per face) when user finished the image
          - 'quit' when Esc was pressed (faces is None)
        """
        self.orig_img = img.copy()
        self.points = []
        self.faces = []
        self._history = []
        self.drag_index = None
        self._r_drag = False
        self._m_drag = False
        self._detected_faces = []
        self._det_idx = -1

        self._create_window_if_needed()
        cv2.setMouseCallback(self.window_name, self._mouse_cb)

        while True:
            disp = self._draw()
            cv2.imshow(self.window_name, disp)
            key = cv2.waitKey(20) & 0xFF
            if key == 27:  # ESC
                # On quit, close the window
                cv2.destroyWindow(self.window_name)
                self._window_created = False
                return "quit", None
            elif key in (13, 10):  # Enter
                # Commit only when all points are filled (no placeholders)
                all_filled = all(self._is_index_filled(i) for i in range(F.total_points()))
                if all_filled:
                    # Commit current face and clear for next
                    self._push_history()
                    self.faces.append(self.points[:])
                    self.points = []
                elif len(self.points) == 0 and len(self.faces) > 0:
                    # Finish image; keep window open (do not destroy) so state like fullscreen persists
                    return "saved", [f[:] for f in self.faces]
            elif key == 32:  # Space -> next subset if complete
                subset_idx = self._current_subset_index()
                if subset_idx < len(F.FEATURES) - 1:
                    if self._subset_complete(subset_idx):
                        # advance by doing nothing; just changes current subset state
                        pass
            elif key == 8:  # Backspace -> previous subset: remove points down to previous subset end
                subset_idx = self._current_subset_index()
                if subset_idx > 0:
                    prev = F.FEATURES[subset_idx - 1]
                    # Trim points to end of previous subset
                    keep = prev.end_index + 1
                    if len(self.points) > keep:
                        self._push_history()
                        self.points = self.points[:keep]
            elif key in (ord('z'), ord('Z'), 26):  # Undo (Z or Ctrl+Z)
                self._undo()
            elif key in (ord('d'), ord('D')):
                # Auto-detect landmarks using face_alignment (optional dependency)
                try:
                    if not self._detected_faces:
                        from .auto_detect import detect_landmarks
                        faces = detect_landmarks(self.orig_img)
                        if not faces:
                            print("Auto-detect: no faces found")
                            continue
                        self._detected_faces = faces
                        self._det_idx = 0
                    else:
                        # Cycle to next detected face
                        self._det_idx = (self._det_idx + 1) % len(self._detected_faces)
                    # Apply current detected face
                    self._push_history()
                    self.points = self._detected_faces[self._det_idx][:]
                except ImportError as e:
                    print(str(e))

        # Unreachable
