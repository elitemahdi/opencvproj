"""Face recognition service - purely in-memory; all persistence is handled by the database layer."""
import json
from typing import Any, Optional

import cv2
import face_recognition
import numpy as np

from app.config import get_settings
from app.models import FaceEncoding


class FaceRecognitionService:
    """Service for face encoding, recognition, and role management.

    All face data lives in `_known_encodings` (in-memory list).
    Persistence is the responsibility of the database layer (`DatabaseService`).
    On startup, call `sync_with_db_faces()` to populate from the DB.
    """

    def __init__(self, tolerance: float | None = None):
        """Initialize the face recognition service."""
        settings = get_settings()
        self.tolerance = tolerance or settings.face_tolerance
        self.face_model = settings.face_model
        self._known_encodings: list[FaceEncoding] = []

    def sync_with_db_faces(self, db_faces: list[Any]) -> None:
        """Sync known encodings directly from database models.

        Call this on startup and after any registration/deletion.
        """
        self._known_encodings = []
        for face in db_faces:
            if face.encoding_json:
                try:
                    encoding = json.loads(face.encoding_json)
                    self._known_encodings.append(
                        FaceEncoding(encoding=encoding, name=face.name, role=face.role or "user")
                    )
                except Exception as e:
                    print(f"Error parsing encoding for {face.name}: {e}")
        print(
            f"In-memory face cache updated: {len(self._known_encodings)} faces "
            f"({[(fe.name, fe.role) for fe in self._known_encodings]})"
        )

    def get_known_encodings(self) -> tuple[list[list[float]], list[str], list[str]]:
        """Get encodings, names, and roles as separate lists."""
        encodings = [fe.encoding for fe in self._known_encodings]
        names = [fe.name for fe in self._known_encodings]
        roles = [fe.role for fe in self._known_encodings]
        return encodings, names, roles

    def detect_faces(self, rgb_image: np.ndarray) -> list[tuple[int, int, int, int]]:
        """Detect face locations in an RGB image. Returns (top, right, bottom, left)."""
        return face_recognition.face_locations(rgb_image, model=self.face_model)

    def encode_face(self, rgb_image: np.ndarray) -> list[np.ndarray]:
        """Generate face encodings from an RGB image."""
        return face_recognition.face_encodings(rgb_image)

    def identify_face(
        self, face_encoding: np.ndarray
    ) -> tuple[bool, str, str, float | None]:
        """
        Compare a face encoding against known faces.

        Returns:
            (is_match, name, role, distance)
        """
        if not self._known_encodings:
            return False, "Unknown Intruder", "unknown", None

        known_encodings = [fe.encoding for fe in self._known_encodings]
        known_names = [fe.name for fe in self._known_encodings]
        known_roles = [fe.role for fe in self._known_encodings]

        matches = face_recognition.compare_faces(
            known_encodings, face_encoding, tolerance=self.tolerance
        )
        distances = face_recognition.face_distance(known_encodings, face_encoding)

        if True in matches:
            best_idx = int(np.argmin(distances))
            return True, known_names[best_idx], known_roles[best_idx], float(distances[best_idx])

        min_dist = float(np.min(distances)) if len(distances) > 0 else None
        return False, "Unknown Intruder", "unknown", min_dist

    def extract_encoding_from_bgr(
        self, bgr_image: np.ndarray
    ) -> tuple[bool, Optional[list[float]]]:
        """
        Validate that a face exists in the image and return its 128-d encoding.

        Returns:
            (success, encoding_list) — encoding_list is None if no face detected.
        """
        rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        face_locations = self.detect_faces(rgb_image)

        if not face_locations:
            return False, None

        encodings = self.encode_face(rgb_image)
        if not encodings:
            return False, None

        return True, encodings[0].tolist()


# Factory function for dependency injection
_face_service: FaceRecognitionService | None = None


def get_face_service() -> FaceRecognitionService:
    """Get or create the face recognition service singleton."""
    global _face_service
    if _face_service is None:
        _face_service = FaceRecognitionService()
    return _face_service