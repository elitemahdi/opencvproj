"""YOLO pose detection service - GPU accelerated person detection and keypoint extraction."""
import warnings
from pathlib import Path
from typing import Any
import cv2
import numpy as np
import torch
from ultralytics import YOLO

# Suppress Ultralytics deprecation & internal warnings
warnings.filterwarnings("ignore", message=".*half.*is deprecated.*")
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="ultralytics.*")

from app.config import get_settings
from app.models import PersonDetection


class YOLOPoseService:
    """Service for YOLO-based person detection and pose estimation with GPU acceleration."""

    def __init__(self, model_path: Path | None = None, device: str | None = None):
        """Initialize the YOLO pose detection service."""
        settings = get_settings()
        self.model_path = model_path or settings.yolo_model_path
        self.device = device or settings.get_device()
        self.is_cuda = self.device == "cuda" or (torch.cuda.is_available() and self.device != "cpu")
        self._model: YOLO | None = None
        self._warmup_done = False

    @property
    def model(self) -> YOLO:
        """Lazy-load the YOLO model."""
        if self._model is None:
            self._model = YOLO(str(self.model_path)).to(self.device)
            if self.is_cuda:
                try:
                    if hasattr(self._model, "model") and self._model.model is not None:
                        self._model.model.half()
                except Exception:
                    pass
            self._warmup()
        return self._model

    def _warmup(self) -> None:
        """Run a dummy inference to warm up the model and CUDA kernels."""
        if self._warmup_done:
            return

        try:
            dummy_img = np.zeros((320, 320, 3), dtype=np.uint8)
            self._model.predict(
                dummy_img,
                imgsz=320,
                device=self.device,
                verbose=False,
            )
            self._warmup_done = True
            print(f"YOLO pose model loaded and warmed up on {self.device.upper()} (FP16: {self.is_cuda})")
        except Exception as e:
            print(f"YOLO warmup error: {e}")

    def predict(self, frame: np.ndarray) -> Any:
        """
        Run high-speed pose detection on a frame using GPU acceleration.

        Returns:
            Ultralytics Results object
        """
        return self.model.predict(
            frame,
            imgsz=320,
            device=self.device,
            verbose=False,
        )

    def extract_detections(
        self, frame: np.ndarray, results: Any
    ) -> list[PersonDetection]:
        """
        Extract person detections with snug, square face bounding boxes from YOLO results.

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

            # Person box coordinates
            p_left, p_top, p_right, p_bottom = map(int, person_box[:4])

            if len(valid_pts) > 0:
                pts_array = np.array(valid_pts)
                min_x, min_y = np.min(pts_array, axis=0)
                max_x, max_y = np.max(pts_array, axis=0)

                face_w = max_x - min_x
                face_h = max_y - min_y

                # Snug fitted square around face (approx 30% margin over keypoints)
                base_size = max(face_w, face_h)
                half_side = int(base_size * 0.65) + 4

                center_x = int((min_x + max_x) / 2)
                center_y = int((min_y + max_y) / 2)

                left = center_x - half_side
                right = center_x + half_side
                top = center_y - half_side
                bottom = center_y + half_side
            else:
                # Fallback: estimate snug square head box from upper portion of person box
                p_w = p_right - p_left
                side = max(30, int(p_w * 0.35))
                center_x = int((p_left + p_right) / 2)
                center_y = p_top + side // 2

                left = center_x - side // 2
                right = center_x + side // 2
                top = p_top
                bottom = p_top + side

            # Clamp to frame bounds while strictly maintaining square dimensions
            if left < 0:
                right -= left
                left = 0
            if top < 0:
                bottom -= top
                top = 0
            if right > w:
                left -= (right - w)
                right = w
            if bottom > h:
                top -= (bottom - h)
                bottom = h

            left = max(0, left)
            top = max(0, top)
            right = min(w, right)
            bottom = min(h, bottom)

            side = min(right - left, bottom - top)
            if side < 15:
                continue

            right = left + side
            bottom = top + side

            # Face box center (matches the center dot drawn in Flutter UI)
            face_center_x = int((left + right) / 2)
            face_center_y = int((top + bottom) / 2)

            # Ground anchor point (feet / body base) for accurate spatial heatmaps
            ground_x = int((p_left + p_right) / 2)
            ground_y = int(min(h - 1, max(0, p_bottom)))

            detection = PersonDetection(
                box=(left, top, right, bottom),
                face_box=(left, top, right, bottom),
                center_point=(face_center_x, face_center_y),  # Face center matching Flutter overlay dot
                ground_point=(ground_x, ground_y),  # Ground contact anchor for movement tracking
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