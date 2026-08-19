"""Heatmap service — accumulates person presence data and renders a visual heatmap overlay."""
import cv2
import numpy as np
from typing import Optional

from app.models import PersonDetection


class HeatmapService:
    """
    Per-camera heatmap accumulator.

    Tracks person presence across frames by accumulating Gaussian blobs at the
    center of each detected person's body bounding box. Renders the result as
    a colorized JPEG overlay over the captured background image.
    """

    def __init__(self, camera_id: str):
        self.camera_id = camera_id
        self._background: Optional[np.ndarray] = None   # BGR background frame
        self._accumulator: Optional[np.ndarray] = None  # float32 heat accumulator
        self._width: int = 0
        self._height: int = 0
        self._frame_count: int = 0

    # ------------------------------------------------------------------
    # Background management
    # ------------------------------------------------------------------

    def set_background(self, bgr_frame: np.ndarray) -> None:
        """Store a BGR frame as the reference background image."""
        self._background = bgr_frame.copy()
        h, w = bgr_frame.shape[:2]
        # Reset accumulator to match new background dimensions
        if self._width != w or self._height != h:
            self._accumulator = np.zeros((h, w), dtype=np.float32)
            self._width = w
            self._height = h
        print(f"[Heatmap:{self.camera_id}] Background set ({w}x{h}).")

    # ------------------------------------------------------------------
    # Detection accumulation
    # ------------------------------------------------------------------

    def add_detections(
        self,
        detections: list[PersonDetection],
        frame_shape: tuple[int, int],  # (height, width) of the processing frame
    ) -> None:
        """
        Accumulate person positions as Gaussian blobs.

        Uses the body bounding-box center (not face center) for better coverage.
        The detections use pixel coordinates from the backend processing frame
        (e.g. 320×240); we scale them to the background resolution if needed.
        """
        if not detections:
            return

        proc_h, proc_w = frame_shape

        # Lazily initialize accumulator
        if self._accumulator is None:
            self._accumulator = np.zeros((proc_h, proc_w), dtype=np.float32)
            self._width = proc_w
            self._height = proc_h

        acc_h, acc_w = self._accumulator.shape
        scale_x = acc_w / proc_w
        scale_y = acc_h / proc_h

        for det in detections:
            # Body-box center (gives better heatmap footprint than face center)
            box_left, box_top, box_right, box_bottom = det.box
            cx = int(((box_left + box_right) / 2) * scale_x)
            cy = int(((box_top + box_bottom) / 2) * scale_y)

            # Gaussian blob radius proportional to person box height
            person_h = int((box_bottom - box_top) * scale_y)
            sigma = max(20, person_h // 2)

            # Draw a soft Gaussian blob at (cx, cy)
            _add_gaussian_blob(self._accumulator, cx, cy, sigma)

        self._frame_count += 1

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def get_heatmap_overlay(self, alpha: float = 0.55) -> bytes:
        """
        Render the accumulated heatmap over the background image.

        Returns:
            JPEG bytes of the composed image.
        """
        if self._accumulator is None or np.max(self._accumulator) == 0:
            # Nothing accumulated yet — return background or blank
            if self._background is not None:
                _, jpeg = cv2.imencode(".jpg", self._background, [cv2.IMWRITE_JPEG_QUALITY, 85])
            else:
                blank = np.zeros((480, 640, 3), dtype=np.uint8)
                _, jpeg = cv2.imencode(".jpg", blank)
            return jpeg.tobytes()

        # Normalize accumulator to 0-255
        acc_norm = self._accumulator.copy()
        max_val = np.max(acc_norm)
        if max_val > 0:
            acc_norm = (acc_norm / max_val * 255).astype(np.uint8)

        # Apply colormap (COLORMAP_JET: blue=cold → red=hot)
        heatmap_color = cv2.applyColorMap(acc_norm, cv2.COLORMAP_JET)

        # Compose over background (or black canvas)
        if self._background is not None:
            bg = cv2.resize(self._background, (self._width, self._height))
        else:
            bg = np.zeros((self._height, self._width, 3), dtype=np.uint8)

        # Blend: areas with zero heat remain background
        heat_mask = (acc_norm > 5).astype(np.float32)  # threshold out noise
        heat_mask_3ch = np.stack([heat_mask] * 3, axis=-1)

        composed = (
            bg.astype(np.float32) * (1 - heat_mask_3ch * alpha)
            + heatmap_color.astype(np.float32) * heat_mask_3ch * alpha
        ).clip(0, 255).astype(np.uint8)

        # Overlay stats text
        cv2.putText(
            composed,
            f"Heatmap | {self.camera_id} | frames: {self._frame_count}",
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        _, jpeg = cv2.imencode(".jpg", composed, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return jpeg.tobytes()

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Reset the heat accumulator (background is preserved)."""
        if self._accumulator is not None:
            self._accumulator.fill(0)
        self._frame_count = 0
        print(f"[Heatmap:{self.camera_id}] Accumulator reset.")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _add_gaussian_blob(
    accumulator: np.ndarray, cx: int, cy: int, sigma: int
) -> None:
    """Add a 2-D Gaussian blob centered at (cx, cy) to the accumulator."""
    h, w = accumulator.shape
    radius = sigma * 3  # 3-sigma covers ~99.7% of the distribution

    x0 = max(0, cx - radius)
    x1 = min(w, cx + radius + 1)
    y0 = max(0, cy - radius)
    y1 = min(h, cy + radius + 1)

    if x0 >= x1 or y0 >= y1:
        return

    # Build the Gaussian kernel over the ROI
    xs = np.arange(x0, x1) - cx
    ys = np.arange(y0, y1) - cy
    xx, yy = np.meshgrid(xs, ys)
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2)).astype(np.float32)

    accumulator[y0:y1, x0:x1] += kernel


# ---------------------------------------------------------------------------
# Singleton registry — one HeatmapService per camera_id
# ---------------------------------------------------------------------------

_heatmap_services: dict[str, HeatmapService] = {}


def get_heatmap_service(camera_id: str) -> HeatmapService:
    """Get (or create) the HeatmapService for a given camera."""
    if camera_id not in _heatmap_services:
        _heatmap_services[camera_id] = HeatmapService(camera_id)
    return _heatmap_services[camera_id]
