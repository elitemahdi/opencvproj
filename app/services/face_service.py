"""Face recognition service - encapsulates all face detection and recognition logic."""
import os
from pathlib import Path
from typing import Any

import cv2
import face_recognition
import numpy as np

from app.config import get_settings
from app.models import FaceEncoding, PersonDetection


class FaceRecognitionService:
    """Service for face encoding, recognition, and management."""

    def __init__(self, faces_dir: Path | None = None, tolerance: float | None = None):
        """Initialize the face recognition service."""
        settings = get_settings()
        self.faces_dir = faces_dir or settings.faces_dir
        self.tolerance = tolerance or settings.face_tolerance
        self.face_model = settings.face_model
        self._known_encodings: list[FaceEncoding] = []
        self._load_encodings()

    def _load_encodings(self) -> None:
        """Load all known face encodings from the faces directory."""
        self._known_encodings = []
        self.faces_dir.mkdir(parents=True, exist_ok=True)

        for filename in os.listdir(self.faces_dir):
            if filename.lower().endswith((".jpg", ".jpeg", ".png")):
                filepath = self.faces_dir / filename
                try:
                    image = face_recognition.load_image_file(filepath)
                    face_encs = face_recognition.face_encodings(image)

                    if face_encs:
                        name = filepath.stem.replace("_", " ").title()
                        self._known_encodings.append(
                            FaceEncoding(encoding=face_encs[0].tolist(), name=name)
                        )
                except Exception as e:
                    print(f"Warning: Failed to load face from {filepath}: {e}")

        print(f"Loaded {len(self._known_encodings)} known faces")

    def reload(self) -> None:
        """Reload encodings from disk (call after registering new faces)."""
        self._load_encodings()

    def get_known_encodings(self) -> tuple[list[list[float]], list[str]]:
        """Get encodings and names as separate lists for face_recognition API."""
        encodings = [fe.encoding for fe in self._known_encodings]
        names = [fe.name for fe in self._known_encodings]
        return encodings, names

    def detect_faces(self, rgb_image: np.ndarray) -> list[tuple[int, int, int, int]]:
        """Detect face locations in an RGB image. Returns (top, right, bottom, left)."""
        return face_recognition.face_locations(rgb_image, model=self.face_model)

    def encode_face(self, rgb_image: np.ndarray) -> list[np.ndarray]:
        """Generate face encodings from an RGB image."""
        return face_recognition.face_encodings(rgb_image)

    def identify_face(
        self, face_encoding: np.ndarray
    ) -> tuple[bool, str, float | None]:
        """
        Compare a face encoding against known faces.

        Returns:
            (is_match, name, distance)
        """
        if not self._known_encodings:
            return False, "Unknown Intruder", None

        known_encodings = [fe.encoding for fe in self._known_encodings]
        known_names = [fe.name for fe in self._known_encodings]

        matches = face_recognition.compare_faces(
            known_encodings, face_encoding, tolerance=self.tolerance
        )
        distances = face_recognition.face_distance(known_encodings, face_encoding)

        if True in matches:
            best_idx = int(np.argmin(distances))
            return True, known_names[best_idx], float(distances[best_idx])

        return False, "Unknown Intruder", float(np.min(distances)) if len(distances) > 0 else None

    def register_face(self, name: str, bgr_image: np.ndarray) -> bool:
        """
        Register a new face from a BGR image.

        Returns True if successful, False if no face detected.
        """
        clean_name = name.strip().lower().replace(" ", "_")
        if not clean_name:
            return False

        rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        face_locations = self.detect_faces(rgb_image)

        if not face_locations:
            return False

        # Save the image
        filepath = self.faces_dir / f"{clean_name}.jpg"
        cv2.imwrite(str(filepath), bgr_image)

        # Reload encodings
        self.reload()
        return True


# Factory function for dependency injection
_face_service: FaceRecognitionService | None = None


def get_face_service() -> FaceRecognitionService:
    """Get or create the face recognition service singleton."""
    global _face_service
    if _face_service is None:
        _face_service = FaceRecognitionService()
    return _face_service