"""Heatmap service for tracking person presence over time with background image support."""
import base64
import json
import time
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from app.config import get_settings
from app.models import HeatmapData, HeatmapBackgroundResponse


class HeatmapService:
    """Service for managing person detection heatmap with background image support."""

    def __init__(self, camera_id: str):
        """Initialize heatmap service for a specific camera."""
        settings = get_settings()
        self.camera_id = camera_id
        self.enabled = settings.heatmap_enabled
        self.decay_factor = settings.heatmap_decay_factor
        self.intensity_increment = settings.heatmap_intensity_increment
        self.background_update_interval = settings.heatmap_background_update_interval
        self.max_intensity = settings.heatmap_max_intensity

        # Heatmap state
        self._heatmap: Optional[np.ndarray] = None
        self._background_image: Optional[np.ndarray] = None
        self._frame_width: int = 0
        self._frame_height: int = 0
        self._frame_count: int = 0
        self._initialized: bool = False

        # Background image storage
        self._background_dir = Path("heatmap_backgrounds")
        self._background_dir.mkdir(parents=True, exist_ok=True)
        self._background_file = self._background_dir / f"{camera_id}_background.jpg"
        self._heatmap_file = self._background_dir / f"{camera_id}_heatmap.json"

        # Load saved background if exists
        self._load_background()

    def _load_background(self) -> None:
        """Load saved background image and heatmap state."""
        if self._background_file.exists():
            try:
                self._background_image = cv2.imread(str(self._background_file))
                if self._background_image is not None:
                    self._frame_height, self._frame_width = self._background_image.shape[:2]
                    self._initialized = True
                    print(f"Loaded heatmap background for {self.camera_id}: {self._frame_width}x{self._frame_height}")
            except Exception as e:
                print(f"Failed to load heatmap background: {e}")

        if self._heatmap_file.exists():
            try:
                with open(self._heatmap_file, "r") as f:
                    data = json.load(f)
                    if "heatmap" in data and "frame_width" in data and "frame_height" in data:
                        h, w = data["frame_height"], data["frame_width"]
                        self._heatmap = np.array(data["heatmap"], dtype=np.float32).reshape(h, w)
                        self._frame_width = w
                        self._frame_height = h
                        self._initialized = True
                        print(f"Loaded heatmap state for {self.camera_id}")
            except Exception as e:
                print(f"Failed to load heatmap state: {e}")

    def _save_background(self) -> None:
        """Save background image and heatmap state."""
        try:
            if self._background_image is not None:
                cv2.imwrite(str(self._background_file), self._background_image)

            if self._heatmap is not None:
                data = {
                    "heatmap": self._heatmap.flatten().tolist(),
                    "frame_width": self._frame_width,
                    "frame_height": self._frame_height,
                    "frame_count": self._frame_count,
                }
                with open(self._heatmap_file, "w") as f:
                    json.dump(data, f)
        except Exception as e:
            print(f"Failed to save heatmap state: {e}")

    def initialize(self, frame: np.ndarray) -> None:
        """Initialize heatmap with first frame dimensions."""
        if self._initialized:
            return

        self._frame_height, self._frame_width = frame.shape[:2]
        self._heatmap = np.zeros((self._frame_height, self._frame_width), dtype=np.float32)
        self._background_image = frame.copy()
        self._initialized = True
        self._save_background()
        print(f"Heatmap initialized for {self.camera_id}: {self._frame_width}x{self._frame_height}")

    def update_heatmap(self, detections: list[tuple[int, int, int, int]]) -> None:
        """Update heatmap with person detections (boxes)."""
        if not self.enabled or not self._initialized or self._heatmap is None:
            return

        self._frame_count += 1

        # Apply decay to entire heatmap
        self._heatmap *= self.decay_factor

        # Add intensity for each detection center point
        for left, top, right, bottom in detections:
            cx = (left + right) // 2
            cy = (top + bottom) // 2

            # Clamp to bounds
            cx = max(0, min(cx, self._frame_width - 1))
            cy = max(0, min(cy, self._frame_height - 1))

            # Add intensity at center with Gaussian-like spread
            # Use a small radius around the center
            radius = max(10, min(self._frame_width, self._frame_height) // 50)
            y_min = max(0, cy - radius)
            y_max = min(self._frame_height, cy + radius + 1)
            x_min = max(0, cx - radius)
            x_max = min(self._frame_width, cx + radius + 1)

            if y_min < y_max and x_min < x_max:
                # Create Gaussian kernel
                yy, xx = np.ogrid[y_min:y_max, x_min:x_max]
                dist_sq = (xx - cx) ** 2 + (yy - cy) ** 2
                kernel = np.exp(-dist_sq / (2 * (radius / 2) ** 2))
                kernel = kernel / kernel.max() * self.intensity_increment
                self._heatmap[y_min:y_max, x_min:x_max] += kernel

        # Clamp to max intensity
        np.clip(self._heatmap, 0, self.max_intensity, out=self._heatmap)

        # Periodically save state
        if self._frame_count % self.background_update_interval == 0:
            self._save_background()

    def get_heatmap_overlay(self, frame: np.ndarray, alpha: float = 0.5) -> np.ndarray:
        """Generate heatmap overlay on frame."""
        if not self._initialized or self._heatmap is None:
            return frame

        # Resize heatmap to frame if needed
        heatmap_resized = self._heatmap
        if heatmap_resized.shape[:2] != frame.shape[:2]:
            heatmap_resized = cv2.resize(heatmap_resized, (frame.shape[1], frame.shape[0]))

        # Normalize heatmap to 0-255
        heatmap_norm = (heatmap_resized * 255).astype(np.uint8)

        # Apply colormap
        heatmap_colored = cv2.applyColorMap(heatmap_norm, cv2.COLORMAP_JET)

        # Blend with frame
        overlay = cv2.addWeighted(frame, 1 - alpha, heatmap_colored, alpha, 0)
        return overlay

    def get_heatmap_data(self) -> HeatmapData:
        """Get heatmap data as serializable model."""
        if not self._initialized or self._heatmap is None:
            return HeatmapData(
                camera_id=self.camera_id,
                enabled=self.enabled,
                frame_width=self._frame_width,
                frame_height=self._frame_height,
                heatmap=[],
                max_intensity=0.0,
            )

        # Downsample heatmap for transmission (reduce data size)
        scale = max(1, self._frame_width // 64)
        small_heatmap = self._heatmap[::scale, ::scale]
        heatmap_flat = small_heatmap.flatten().tolist()

        return HeatmapData(
            camera_id=self.camera_id,
            enabled=self.enabled,
            frame_width=self._frame_width,
            frame_height=self._frame_height,
            heatmap=heatmap_flat,
            scale_factor=scale,
            max_intensity=float(np.max(self._heatmap)) if self._heatmap.size > 0 else 0.0,
        )

    def set_background_image(self, frame: np.ndarray) -> HeatmapBackgroundResponse:
        """Set/update the background image for heatmap overlay."""
        if not self._initialized:
            self.initialize(frame)
        else:
            self._background_image = frame.copy()
            self._frame_height, self._frame_width = frame.shape[:2]
            self._heatmap = np.zeros((self._frame_height, self._frame_width), dtype=np.float32)
            self._frame_count = 0
            self._save_background()

        return HeatmapBackgroundResponse(
            status="success",
            message="Background image updated",
            camera_id=self.camera_id,
            frame_width=self._frame_width,
            frame_height=self._frame_height,
        )

    def get_background_image(self) -> Optional[str]:
        """Get background image as base64 encoded string."""
        if self._background_image is None:
            return None

        _, buffer = cv2.imencode(".jpg", self._background_image, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return base64.b64encode(buffer).decode("utf-8")

    def reset_heatmap(self) -> HeatmapBackgroundResponse:
        """Reset heatmap accumulation (keep background)."""
        if self._initialized and self._heatmap is not None:
            self._heatmap.fill(0)
            self._frame_count = 0
            self._save_background()
            return HeatmapBackgroundResponse(
                status="success",
                message="Heatmap reset",
                camera_id=self.camera_id,
                frame_width=self._frame_width,
                frame_height=self._frame_height,
            )
        return HeatmapBackgroundResponse(
            status="error",
            message="Heatmap not initialized",
            camera_id=self.camera_id,
            frame_width=0,
            frame_height=0,
        )

    def toggle_enabled(self, enabled: bool) -> HeatmapBackgroundResponse:
        """Enable or disable heatmap."""
        self.enabled = enabled
        return HeatmapBackgroundResponse(
            status="success",
            message=f"Heatmap {'enabled' if enabled else 'disabled'}",
            camera_id=self.camera_id,
            frame_width=self._frame_width,
            frame_height=self._frame_height,
        )


# Factory for dependency injection
_heatmap_services: dict[str, HeatmapService] = {}


def get_heatmap_service(camera_id: str) -> HeatmapService:
    """Get or create heatmap service for a camera."""
    if camera_id not in _heatmap_services:
        _heatmap_services[camera_id] = HeatmapService(camera_id)
    return _heatmap_services[camera_id]