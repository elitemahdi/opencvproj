"""YOLO pose detection service - encapsulates person detection and keypoint extraction."""
import cv2
import numpy as np
import torch
from pathlib import Path
from typing import Any

from ultralytics import YOLO

from app.config import get_settings
from app.models import PersonDetection


class YOLOPoseService:
    """Service for YOLO-based person detection and pose estimation."""

    def __init__(self, model_path: Path | None = None, device: str | None = None):
        """Initialize the YOLO pose detection service."""
        settings = get_settings()
        self.model_path = model_path or settings.yolo_model_path
        self.device = device or settings.get_device()
        self._model: YOLO | None = None
        self._warmup_done = False

    @property
    def model(self) -> YOLO:
        """Lazy-load the YOLO model."""
        if self._model is None:
            self._model = YOLO(str(self.model_path)).to(self.device)
            self._warmup()
        return self._model

    def _warmup(self) -> None:
        """Run a dummy inference to warm up the model (especially important for CUDA)."""
        if self._warmup_done:
            return

        if self.device == "cuda":
            dummy_img = np.zeros((320, 320, 3), dtype=np.uint8)
            self._model(dummy_img, verbose=False, device=self.device)

        self._warmup_done = True
        print(f"YOLO model loaded on {self.device.upper()}")

    def predict(self, frame: np.ndarray) -> Any:
        """
        Run pose detection on a frame.

        Returns:
            Ultralytics Results object
        """
        return self.model.predict(frame, device=self.device, verbose=False)

    def extract_detections(
        self, frame: np.ndarray, results: Any
    ) -> list[PersonDetection]:
        """
        Extract person detections with face bounding boxes from YOLO results.

        Returns:
            List of PersonDetection objects
        """
        detections = []
        h, w, _ = frame.shape

        if (
            not results
            or len(results) == 0
            or results[0].keypoints is None
            or results[0].boxes is None
        ):
            return detections

        keypoints_data = results[0].keypoints.data.cpu().numpy()
        boxes_data = results[0].boxes.xyxy.cpu().numpy()

        for keypoints, person_box in zip(keypoints_data, boxes_data):
            # Extract face keypoints (first 5: nose, left_eye, right_eye, left_ear, right_ear)
            face_pts = keypoints[:5]
            valid_pts = [pt[:2] for pt in face_pts if pt[2] > 0.3]

            # Person box coordinates (for body center calculation)
            p_left, p_top, p_right, p_bottom = map(int, person_box[:4])

            if len(valid_pts) > 0:
                pts_array = np.array(valid_pts)
                min_x, min_y = np.min(pts_array, axis=0)
                max_x, max_y = np.max(pts_array, axis=0)

                # Face width and height from keypoints
                face_w = max_x - min_x
                face_h = max_y - min_y

                # Make a square crop centered on face keypoints
                # Use the larger dimension + padding for both width and height
                size = max(face_w, face_h)
                pad = int(size * 0.5) + 10  # 50% padding + 10px

                center_x = int((min_x + max_x) / 2)
                center_y = int((min_y + max_y) / 2)

                left = max(0, center_x - size // 2 - pad)
                top = max(0, center_y - size // 2 - pad)
                right = min(w, center_x + size // 2 + pad)
                bottom = min(h, center_y + size // 2 + pad)
            else:
                # Fallback: use upper portion of person bounding box
                left, top, right = p_left, p_top, p_right
                bottom = p_top + int((p_bottom - p_top) * 0.3)

            # Validate crop
            if left >= right or top >= bottom:
                continue

            # Use PERSON body center for zone checking (not face center)
            person_center_x = int((p_left + p_right) / 2)
            person_center_y = int((p_top + p_bottom) / 2)

            detection = PersonDetection(
                box=(left, top, right, bottom),
                face_box=(left, top, right, bottom),
                center_point=(person_center_x, person_center_y),  # Person body center for zone checking
            )
            detections.append(detection)

        return detections


# Factory function for dependency injection
_yolo_service: YOLOPoseService | None = None


def get_yolo_service() -> YOLOPoseService:
    """Get or create the YOLO pose service singleton."""
    global _yolo_service
    if _yolo_service is None:
        _yolo_service = YOLOPoseService()
    return _yolo_service