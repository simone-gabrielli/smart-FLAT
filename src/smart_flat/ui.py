from __future__ import annotations

import cv2
import numpy as np
import os
from typing import List, Optional, Tuple

try:
    # Optional, used for file dialog when loading 3D model XML
    import tkinter as _tk
    from tkinter import filedialog as _fd
    _TK_AVAILABLE = True
except Exception:
    _TK_AVAILABLE = False

try:
    from smart_flat.three_d import (
        parse_3d_xml,
        project_weak_perspective,
        init_params_for_image,
        euler_degrees_to_matrix,
    )
except Exception:
    # Fallback: local import path if mirrored in this package (not present by default)
    parse_3d_xml = None  # type: ignore
    project_weak_perspective = None  # type: ignore
    init_params_for_image = None  # type: ignore

from . import features as F


class Annotator:
    def __init__(self, window_scale: float = 1.0):
        self.window_name = "smart-FLAT"
        self.window_scale = max(0.2, min(window_scale, 3.0))
        self.display_img = None  # type: Optional[np.ndarray]
        self.orig_img = None     # type: Optional[np.ndarray]
        self.points: List[Tuple[int, int]] = []
        # Each face entry will be a dict with keys: 'xy' (List[Tuple[int,int]]), 'z_fa' (List[float]), 'z_proj' (List[float])
        self.faces: List[dict] = []
        self._history: List[Tuple[List[Tuple[int, int]], List[List[Tuple[int, int]]]]] = []
        self.drag_index: Optional[int] = None
        self._r_drag: bool = False
        self._m_drag: bool = False
        self._detected_faces: List[List[Tuple[int, int]]] = []
        self._det_idx: int = -1
        self._window_created: bool = False
        self.radius = 2
        # 3D projection state
        self._model3d = None  # type: Optional[np.ndarray]
        self._proj_params = None  # type: Optional[dict]
        self._proj_pts2d = None  # type: Optional[List[Tuple[int, int]]]
        self._proj_axis = 'yaw'  # current axis to tweak: 'yaw'|'pitch'|'roll'
        self._managing_3d = False  # Only show controls and overlay when managing a loaded 3D model
        # Debug toggle for verbose prints
        self._dbg = False
        # 3D mode: 'none' | 'rotate' | 'translate'
        self._proj_mode = 'none'
        self._model3d_path: Optional[str] = None  # remember last loaded XML path
        # input overlay (for 3D XML path when Tk is unavailable)
        self._input_path_mode = False
        self._input_buffer = ""
        # 3D mouse drag state
        self._drag3d_kind: Optional[str] = None  # 'rotate' | 'translate' | None
        self._drag3d_anchor: Optional[Tuple[int, int]] = None
        self._drag3d_params0: Optional[dict] = None
        # Depth buffer per landmark
        self._z: List[float] = []        # current committed z (from FA or projection)
        self._proj_z: Optional[List[float]] = None  # z from current temp projection (for overlay / apply)
    # Calibration subset (indices into landmark set). Default to stable anchors.
    # You can toggle usage at runtime; requires n >= 3 valid correspondences.
    self._calib_indices: List[int] = [30, 36, 45, 48, 54]
    self._use_subset_calib: bool = True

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

    def _all_filled(self) -> bool:
        return all(self._is_index_filled(i) for i in range(F.total_points()))

    def _first_missing_global(self) -> Optional[int]:
        for i in range(F.total_points()):
            if not self._is_index_filled(i):
                return i
        return None

    def _can_add_point(self) -> bool:
        # Global rule: allow adding if not all indices are filled yet
        return not self._all_filled()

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
        # Deep-copy face dicts safely
        faces_copy = []
        for f in self.faces:
            if isinstance(f, dict):
                faces_copy.append({
                    "xy": f.get("xy", [])[:],
                    "z": f.get("z", [])[:],
                })
            else:
                # backward compatibility if faces was list of lists
                faces_copy.append(f[:])
        self._history.append((self.points[:], faces_copy))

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
            cv2.putText(canvas, str(i), (x + 4, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.2, color, 1, cv2.LINE_AA)

        # Overlay projected 3D points if present and in manage mode
        if self._managing_3d and self._proj_pts2d is not None:
            for i, (x, y) in enumerate(self._proj_pts2d):
                cv2.circle(canvas, (x, y), max(1, self.radius), (255, 255, 0), thickness=1, lineType=cv2.LINE_AA)
                # cv2.putText(canvas, str(i), (x + 3, y + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.2, (255, 255, 0), 1, cv2.LINE_AA)

        # Status overlay
        subset_idx = self._current_subset_index()
        subset = F.FEATURES[subset_idx]
        within = self._subset_filled_count(subset)
        status = f"Feature: {subset.name} ({within}/{subset.count})  Total: {len(self.points)}/{F.total_points()}  Faces: {len(self.faces)}"
        if self._managing_3d:
            if self._proj_mode == 'rotate':
                mode_help = "[Mouse L-drag] rotate (Shift=roll)  [Arrows] rotate  [+/-] scale  [S] match-scale  [I] idx-mode  [C] confirm  [X] cancel"
            elif self._proj_mode == 'translate':
                mode_help = "[Mouse M-drag] translate  [Arrows] move  [+/-] scale  [S] match-scale  [I] idx-mode  [C] confirm  [X] cancel"
            else:
                mode_help = "[Mouse L-drag] rotate (Shift=roll)  [Mouse M-drag] translate  [+/-] scale  [S] match-scale  [I] idx-mode  [A] apply-missing  [C] confirm  [X] cancel"
            help1 = f"[3D] {mode_help}  [Z] undo  [Enter] commit  [Esc] quit"
        else:
            help1 = "[D] auto-3D  [P] load3D  [Z] undo  [Enter] commit  [Esc] quit"
        overlay = canvas.copy()
        top_bar_h = 40
        if self._managing_3d and self._proj_pts2d is not None and self._proj_params is not None:
            top_bar_h = 60
        cv2.rectangle(overlay, (0, 0), (overlay.shape[1], top_bar_h), (0, 0, 0), -1)
        alpha = 0.5
        canvas = cv2.addWeighted(overlay, alpha, canvas, 1 - alpha, 0)
        cv2.putText(canvas, status, (10, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, help1, (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)
        if self._managing_3d and self._proj_pts2d is not None and self._proj_params is not None:
            p = self._proj_params
            idx_mode = "subset" if self._use_subset_calib else "all"
            info = f"3D: mode={self._proj_mode} axis={self._proj_axis} yaw={p['yaw']:.1f} pitch={p['pitch']:.1f} roll={p['roll']:.1f} scale={p['scale']:.2f} tx={p['tx']:.0f} ty={p['ty']:.0f}  calib:{idx_mode}"
            cv2.putText(canvas, info, (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 220, 255), 1, cv2.LINE_AA)

        # Input overlay for manual 3D XML path
        if self._input_path_mode:
            h, w = canvas.shape[:2]
            box_h = 60
            cv2.rectangle(canvas, (0, h - box_h), (w, h), (0, 0, 0), -1)
            prompt = "Enter 3D XML path (Enter=OK, Esc=cancel):"
            cv2.putText(canvas, prompt, (10, h - box_h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
            shown = self._input_buffer[-80:]
            cv2.putText(canvas, shown + "|", (10, h - box_h + 42), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 255, 200), 1, cv2.LINE_AA)

        if self.window_scale != 1.0:
            canvas = cv2.resize(canvas, None, fx=self.window_scale, fy=self.window_scale, interpolation=cv2.INTER_LINEAR)
        return canvas

    def _recompute_projection(self) -> None:
        if self._model3d is None or self._proj_params is None or self.orig_img is None or project_weak_perspective is None:
            self._proj_pts2d = None
            self._proj_z = None
            return
        p = self._proj_params
        pts2 = project_weak_perspective(
            self._model3d,
            yaw=float(p["yaw"]),
            pitch=float(p["pitch"]),
            roll=float(p["roll"]),
            scale=float(p["scale"]),
            tx=float(p["tx"]),
            ty=float(p["ty"]),
            center=p.get("center"),
        )
        # Also compute rotated depth (z) in model coordinates (before scale/translate)
        try:
            C = p.get("center")
            center = C if C is not None else self._model3d.mean(axis=0, keepdims=True)
            X = self._model3d.astype(np.float32) - center
            R = euler_degrees_to_matrix(float(p["yaw"]), float(p["pitch"]), float(p["roll"]))
            Xr = (R @ X.T).T
            # Scale z into pixel-like units using the same scale used for x/y
            z_raw = Xr[:, 2].astype(np.float32) * float(p["scale"])
            z_arr = z_raw.copy()
            # Optional: calibrate projected z to face-alignment z scale via linear fit (a*z + b)
            try:
                if self._z and any(abs(v) > 1e-9 for v in self._z):
                    n = min(len(self._z), z_arr.shape[0])
                    # Determine which indices to use for calibration
                    if self._use_subset_calib:
                        idxs = [i for i in self._calib_indices if i < n and abs(self._z[i]) > 1e-9]
                    else:
                        idxs = [i for i in range(n) if abs(self._z[i]) > 1e-9]
                    # First: align sign if FA and projection trends are opposite
                    if len(idxs) >= 2:
                        import numpy as _np
                        sgn_score = float(_np.dot(_np.array([z_arr[i] for i in idxs], dtype=_np.float32),
                                                  _np.array([self._z[i] for i in idxs], dtype=_np.float32)))
                        if sgn_score < 0:
                            z_arr = -z_arr
                            if self._dbg:
                                print("[3D] z sign flipped to match FA orientation", flush=True)
                        # Then fit linear scale + offset
                        import numpy as _np
                        x = _np.array([z_arr[i] for i in idxs], dtype=_np.float32)
                        y = _np.array([self._z[i] for i in idxs], dtype=_np.float32)
                        # Solve least squares for [a,b]
                        A = _np.stack([x, _np.ones_like(x)], axis=1)
                        sol, *_ = _np.linalg.lstsq(A, y, rcond=None)
                        a = float(sol[0])
                        b = float(sol[1])
                        z_arr = a * z_arr + b
                        if self._dbg:
                            used = idxs[:]
                            print(f"[3D] z calibration a={a:.4f} b={b:.4f} using {len(idxs)} pts  idx={used}", flush=True)
                    elif len(idxs) == 1 and abs(z_arr[idxs[0]]) > 1e-9:
                        a = float(self._z[idxs[0]] / z_arr[idxs[0]])
                        z_arr = a * z_arr
                        if self._dbg:
                            print(f"[3D] z calibration single-point a={a:.4f}", flush=True)
            except Exception as _e:
                if self._dbg:
                    print(f"[3D] z calibration failed: {_e}", flush=True)
            self._proj_z = [float(v) for v in z_arr]
        except Exception:
            self._proj_z = None
        h, w = self.orig_img.shape[:2]
        pts2[:, 0] = np.clip(pts2[:, 0], 0, w - 1)
        pts2[:, 1] = np.clip(pts2[:, 1], 0, h - 1)
        self._proj_pts2d = [(int(round(x)), int(round(y))) for x, y in pts2]
        if self._dbg:
            xs = pts2[:, 0]
            ys = pts2[:, 1]
            print(f"[3D] recompute: yaw={p['yaw']} pitch={p['pitch']} roll={p['roll']} scale={p['scale']} tx={p['tx']} ty={p['ty']}", flush=True)
            print(f"[3D] recompute: x[{xs.min():.1f},{xs.max():.1f}] y[{ys.min():.1f},{ys.max():.1f}] n={len(self._proj_pts2d)}", flush=True)

    # --- Calibration utilities ---
    def _get_valid_calib_indices(self) -> List[int]:
        """Return indices usable for calibration based on current data and mode.
        Requires: projected 2D set, current points (xy), and (optionally) z.
        """
        total = min(len(self.points), len(self._proj_pts2d) if self._proj_pts2d is not None else 0)
        if total <= 0:
            return []
        if self._use_subset_calib:
            idxs = [i for i in self._calib_indices if i < total and not self._is_placeholder(self.points[i])]
        else:
            idxs = [i for i in range(total) if not self._is_placeholder(self.points[i])]
        return idxs

    @staticmethod
    def _estimate_xy_scale_tx_ty(P: np.ndarray, Q: np.ndarray) -> Tuple[float, float, float]:
        """Estimate similarity scale and translation s, tx, ty to best align P -> Q in least squares.
        P, Q: Nx2 arrays (float). Returns (s, tx, ty)."""
        assert P.shape == Q.shape and P.shape[1] == 2
        N = P.shape[0]
        if N < 2:
            return 1.0, 0.0, 0.0
        muP = P.mean(axis=0)
        muQ = Q.mean(axis=0)
        P0 = P - muP
        Q0 = Q - muQ
        denom = float(np.sum(P0 * P0))
        if denom < 1e-12:
            return 1.0, float(muQ[0] - muP[0]), float(muQ[1] - muP[1])
        s = float(np.sum(P0 * Q0) / denom)
        tx = float(muQ[0] - s * muP[0])
        ty = float(muQ[1] - s * muP[1])
        return s, tx, ty

    @staticmethod
    def _estimate_z_linear(zp: np.ndarray, zt: np.ndarray) -> Tuple[float, float, bool]:
        """Estimate z calibration zt ~= a*zp + b with optional sign flip on zp.
        Returns (a, b, flipped).
        """
        assert zp.shape == zt.shape
        if zp.size < 2:
            return 1.0, 0.0, False
        sgn = float(np.dot(zp, zt))
        flipped = False
        if sgn < 0:
            zp = -zp
            flipped = True
        A = np.stack([zp, np.ones_like(zp)], axis=1)
        sol, *_ = np.linalg.lstsq(A, zt, rcond=None)
        a = float(sol[0])
        b = float(sol[1])
        return a, b, flipped

    def _apply_match_scale(self) -> None:
        """Use n>=3 corresponding points (model-projected vs auto-detected) to match scale and translation.
        - Adjust 2D projection parameters: scale, tx, ty (least-squares over selected indices)
        - Calibrate z via linear fit (a*z+b) using the same indices (applied implicitly on next recompute)
        """
        if not self._managing_3d or self._proj_params is None or self._proj_pts2d is None:
            print("[3D] match-scale: 3D manage mode not active", flush=True)
            return
        idxs = self._get_valid_calib_indices()
        if len(idxs) < 3:
            print(f"[3D] match-scale: need >=3 valid points, have {len(idxs)}", flush=True)
            return
        # Build arrays
        P = np.array([self._proj_pts2d[i] for i in idxs], dtype=np.float32)
        Q = np.array([self.points[i] for i in idxs], dtype=np.float32)
        s, tx, ty = self._estimate_xy_scale_tx_ty(P, Q)
        # Update projection params
        self._proj_params['scale'] = float(self._proj_params['scale']) * float(s)
        self._proj_params['tx'] = float(self._proj_params['tx']) + float(tx)
        self._proj_params['ty'] = float(self._proj_params['ty']) + float(ty)
        # Recompute to refresh proj points and z
        self._recompute_projection()
        # Report
        try:
            used = idxs[:]
            print(f"[3D] match-scale: n={len(idxs)} s*={s:.4f} tx+= {tx:.2f} ty+= {ty:.2f}  idx={used}", flush=True)
        except Exception:
            pass

    def _load_3d_model_path(self, path: str) -> bool:
        if parse_3d_xml is None or init_params_for_image is None:
            print("3D: three_d utilities not available", flush=True)
            return False
        try:
            pts3d = parse_3d_xml(path)
            if pts3d.shape[0] == 0:
                print("3D XML: no points parsed", flush=True)
                return False
            self._model3d = pts3d
            self._model3d_path = path
            if self.orig_img is not None:
                self._proj_params = init_params_for_image(self.orig_img.shape, pts3d)
            else:
                self._proj_params = {"yaw": 0.0, "pitch": 0.0, "roll": 0.0, "scale": 1.0, "tx": 0.0, "ty": 0.0, "center": pts3d.mean(axis=0, keepdims=True)}
            self._proj_axis = 'yaw'
            self._recompute_projection()
            print(f"3D: Loaded {pts3d.shape[0]} pts from {path}", flush=True)
            self._managing_3d = True
            return True
        except Exception as e:
            print(f"3D: Failed to load XML ({e})", flush=True)
            return False

    def _load_3d_model_dialog(self) -> None:
        path: Optional[str] = None
        if _TK_AVAILABLE:
            try:
                root = _tk.Tk()
                root.withdraw()
                root.attributes('-topmost', True)
                path = _fd.askopenfilename(title="Select 3D landmarks XML", filetypes=[("XML files", "*.xml"), ("All files", "*.*")])
                root.destroy()
            except Exception:
                path = None
        if not path:
            if not _TK_AVAILABLE:
                # Enable inline path entry mode
                self._input_path_mode = True
                self._input_buffer = ""
                print("3D: Type path and press Enter", flush=True)
            else:
                print("3D: No file selected", flush=True)
            return
        self._load_3d_model_path(path)

    def _apply_projection_fill_missing(self) -> None:
        if self._proj_pts2d is None:
            return
        expected = F.total_points()
        n_avail = min(len(self._proj_pts2d), expected)
        # Fill any globally missing indices by their id (index), skipping those already set
        self._push_history()
        for idx in range(n_avail):
            if not self._is_index_filled(idx):
                x, y = self._proj_pts2d[idx]
                self._set_point(idx, x, y)

    def _confirm_projection(self) -> None:
        """Apply projected points to fill missing, then exit 3D manage mode."""
        if self._proj_pts2d is None:
            return
        # Always capture projection z for all available indices into unified self._z
        if self._proj_z is not None:
            total = F.total_points()
            n_avail = min(len(self._proj_z), total)
            if len(self._z) < n_avail:
                self._z.extend([0.0] * (n_avail - len(self._z)))
            for idx in range(n_avail):
                self._z[idx] = float(self._proj_z[idx])
        # Fill 2D where missing
        self._apply_projection_fill_missing()
        # Keep cached model; clear only transient projection state and leave manage mode
        self._proj_params = None
        self._proj_pts2d = None
        self._managing_3d = False
        print("3D: Confirmed and applied", flush=True)

    def _cancel_projection(self) -> None:
        """Discard 3D projection and exit manage mode."""
        # Keep cached model; clear only transient projection state
        self._proj_params = None
        self._proj_pts2d = None
        self._managing_3d = False
        print("3D: Canceled", flush=True)

    def _mouse_cb(self, event, x, y, flags, param):
        if self.orig_img is None:
            return
        ox, oy = self._to_orig(x, y)

        # 3D manage mode: use mouse to adjust 3D transform instead of editing points
        if self._managing_3d and self._proj_params is not None:
            ROT_PER_PX = 0.25  # degrees per pixel
            MOVE_PER_PX = 1.0  # translation pixels per pixel

            if event == cv2.EVENT_LBUTTONDOWN:
                # Begin rotation drag
                self._drag3d_kind = 'rotate'
                self._drag3d_anchor = (ox, oy)
                self._drag3d_params0 = dict(self._proj_params)
            elif event == cv2.EVENT_MBUTTONDOWN:
                # Begin translation drag
                self._drag3d_kind = 'translate'
                self._drag3d_anchor = (ox, oy)
                self._drag3d_params0 = dict(self._proj_params)
            elif event == cv2.EVENT_MOUSEMOVE and self._drag3d_kind and self._drag3d_anchor and self._drag3d_params0:
                dx = ox - self._drag3d_anchor[0]
                dy = oy - self._drag3d_anchor[1]
                if self._drag3d_kind == 'rotate':
                    # Shift modifies to roll; otherwise yaw/pitch from dx/dy
                    if flags & cv2.EVENT_FLAG_SHIFTKEY:
                        self._proj_params['roll'] = float(self._drag3d_params0['roll']) + dx * ROT_PER_PX
                    else:
                        self._proj_params['yaw'] = float(self._drag3d_params0['yaw']) + dx * ROT_PER_PX
                        self._proj_params['pitch'] = float(self._drag3d_params0['pitch']) - dy * ROT_PER_PX
                    self._recompute_projection()
                elif self._drag3d_kind == 'translate':
                    self._proj_params['tx'] = float(self._drag3d_params0['tx']) + dx * MOVE_PER_PX
                    self._proj_params['ty'] = float(self._drag3d_params0['ty']) + dy * MOVE_PER_PX
                    self._recompute_projection()
            elif event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_MBUTTONUP):
                self._drag3d_kind = None
                self._drag3d_anchor = None
                self._drag3d_params0 = None
            return  # do not fall through to point editing while managing 3D

        # Default behavior: manual point editing disabled (only auto/3D projection allowed)
        # Swallow mouse events silently when not in 3D manage mode.
        return

    def annotate(self, img: np.ndarray) -> Tuple[str, Optional[List[dict]]]:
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
        self._z = []

        self._create_window_if_needed()
        cv2.setMouseCallback(self.window_name, self._mouse_cb)

        while True:
            disp = self._draw()
            cv2.imshow(self.window_name, disp)
            # Use waitKeyEx to capture extended keys (arrows)
            key = cv2.waitKeyEx(20)
            # Handle inline path input mode first
            if self._input_path_mode:
                if key in (27,):  # Esc cancel
                    self._input_path_mode = False
                    print("3D: Canceled", flush=True)
                    continue
                elif key in (13, 10):  # Enter confirm
                    path = self._input_buffer.strip().strip('"')
                    if path and os.path.exists(path):
                        self._load_3d_model_path(path)
                        self._input_path_mode = False
                        self._input_buffer = ""
                    else:
                        print("3D: Path not found", flush=True)
                    continue
                elif key in (8, 255):  # Backspace/Delete
                    if self._input_buffer:
                        self._input_buffer = self._input_buffer[:-1]
                    continue
                elif 32 <= key <= 126:
                    self._input_buffer += chr(key)
                    if len(self._input_buffer) > 512:
                        self._input_buffer = self._input_buffer[-512:]
                    continue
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
                    total = F.total_points()
                    xy = self.points[:]
                    # Ensure depth array is sized to total points
                    z_list = [(self._z[i] if i < len(self._z) else 0.0) for i in range(total)]
                    self.faces.append({"xy": xy, "z": z_list})
                    # reset for next face
                    self.points = []
                    self._z = []
                elif len(self.points) == 0 and len(self.faces) > 0:
                    # Finish image; keep window open (do not destroy) so state like fullscreen persists
                    out_faces = []
                    for f in self.faces:
                        out_faces.append({
                            "xy": f.get("xy", [])[:],
                            "z": f.get("z", [])[:],
                        })
                    return "saved", out_faces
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
                        if len(self._z) > keep:
                            self._z = self._z[:keep]
            elif key in (ord('z'), ord('Z'), 26):  # Undo (Z or Ctrl+Z)
                self._undo()
            elif key in (ord('d'), ord('D')):
                # Auto-detect landmarks with depth using face_alignment (optional dependency)
                try:
                    if not self._detected_faces:
                        from .auto_detect import detect_landmarks_3d
                        faces = detect_landmarks_3d(self.orig_img)
                        if not faces:
                            print("Auto-detect: no faces found", flush=True)
                            continue
                        self._detected_faces = faces  # List[(xy, z_fa)]
                        self._det_idx = 0
                    else:
                        # Cycle to next detected face
                        self._det_idx = (self._det_idx + 1) % len(self._detected_faces)
                    # Apply current detected face
                    self._push_history()
                    xy, z_fa = self._detected_faces[self._det_idx]
                    self.points = xy[:]
                    # set depth array length
                    total = F.total_points()
                    self._z = [(z_fa[i] if i < len(z_fa) else 0.0) for i in range(total)]
                    print(f"Auto: face {self._det_idx+1}/{len(self._detected_faces)}", flush=True)
                except ImportError:
                    print("Auto-detect not available", flush=True)
            elif key == ord('p'):
                # Reuse cached model if available; otherwise open dialog
                if self._model3d is not None:
                    if self.orig_img is not None and init_params_for_image is not None:
                        self._proj_params = init_params_for_image(self.orig_img.shape, self._model3d)
                    else:
                        self._proj_params = {"yaw": 0.0, "pitch": 0.0, "roll": 0.0, "scale": 1.0, "tx": 0.0, "ty": 0.0, "center": self._model3d.mean(axis=0, keepdims=True)}
                    self._proj_axis = 'yaw'
                    self._managing_3d = True
                    self._recompute_projection()
                    print("3D: Using cached model", flush=True)
                else:
                    self._load_3d_model_dialog()
            elif key == ord('P'):
                # Force choose a new model
                self._load_3d_model_dialog()
            elif key in (ord('v'),):
                self._dbg = not self._dbg
                print(f"[3D] debug={'ON' if self._dbg else 'OFF'}  managing={self._managing_3d}  pts2d={'set' if self._proj_pts2d is not None else 'None'}", flush=True)
            # 3D manage mode controls
            elif self._managing_3d and key in (ord('a'),):
                self._apply_projection_fill_missing()
            elif self._managing_3d and key in (ord('c'),):
                self._confirm_projection()
            elif self._managing_3d and key in (ord('x'),):
                self._cancel_projection()
            elif self._managing_3d and key in (ord('s'), ord('S')):
                # Match scale/translation using selected indices
                self._apply_match_scale()
            elif self._managing_3d and key in (ord('i'), ord('I')):
                self._use_subset_calib = not self._use_subset_calib
                mode = "subset" if self._use_subset_calib else "all"
                print(f"[3D] calib index mode: {mode}  default subset={self._calib_indices}", flush=True)
            elif self._managing_3d and key in (ord('1'),):
                self._proj_axis = 'yaw'
            elif self._managing_3d and key in (ord('2'),):
                self._proj_axis = 'pitch'
            elif self._managing_3d and key in (ord('3'),):
                self._proj_axis = 'roll'
            elif self._managing_3d and key in (ord('r'),):
                self._proj_mode = 'rotate'
            elif self._managing_3d and key in (ord('t'),):
                self._proj_mode = 'translate'
            # Optional: Shift+R to reset parameters
            elif self._managing_3d and key in (ord('R'),):
                if self._model3d is not None and self.orig_img is not None and init_params_for_image is not None:
                    self._proj_params = init_params_for_image(self.orig_img.shape, self._model3d)
                    self._recompute_projection()
            # Extended keys: arrows for rotate or translate (support X11 and Windows key codes)
            elif self._managing_3d and key in (65361, 65362, 65363, 65364, 2424832, 2490368, 2555904, 2621440):  # left, up, right, down
                if self._proj_params is None:
                    continue
                ROT_STEP = 2.0
                MOVE_STEP = 5.0
                if self._proj_mode == 'rotate':
                    delta = 0.0
                    if key in (65361, 2424832, 65364, 2621440):  # left or down
                        delta = -ROT_STEP
                    elif key in (65363, 2555904, 65362, 2490368):  # right or up
                        delta = ROT_STEP
                    self._proj_params[self._proj_axis] = float(self._proj_params[self._proj_axis]) + delta
                    self._recompute_projection()
                elif self._proj_mode == 'translate':
                    if key in (65361, 2424832):  # left
                        self._proj_params['tx'] = float(self._proj_params['tx']) - MOVE_STEP
                    elif key in (65363, 2555904):  # right
                        self._proj_params['tx'] = float(self._proj_params['tx']) + MOVE_STEP
                    elif key in (65362, 2490368):  # up
                        self._proj_params['ty'] = float(self._proj_params['ty']) - MOVE_STEP
                    elif key in (65364, 2621440):  # down
                        self._proj_params['ty'] = float(self._proj_params['ty']) + MOVE_STEP
                    self._recompute_projection()
            # Scale with +/- in any 3D mode (include numpad +/-, common keycodes 107/109)
            elif self._managing_3d and key in (ord('-'), ord('_'), 109):
                if self._proj_params is not None:
                    self._proj_params['scale'] = float(self._proj_params['scale']) * 0.95
                    self._recompute_projection()
            elif self._managing_3d and key in (ord('+'), ord('='), 107):
                if self._proj_params is not None:
                    self._proj_params['scale'] = float(self._proj_params['scale']) * 1.05
                    self._recompute_projection()
            elif key != -1:
                print(f"Unknown key: {key}", flush=True)
        # Unreachable
