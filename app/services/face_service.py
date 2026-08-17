"""Face recognition service - encapsulates face encoding, recognition, and role management via database."""
import json
from typing import Any, Optional

import cv2
import face_recognition
import numpy as np

from app.config import get_settings
from app.models import FaceEncoding


class FaceRecognitionService:
    """Service for face encoding, recognition, and role management (pure database & memory)."""

    def __init__(self, tolerance: float | None = None):
        """Initialize the face recognition service."""
        settings = get_settings()
        self.tolerance = tolerance or settings.face_tolerance
        self.face_model = settings.face_model
        self._known_encodings: list[FaceEncoding] = []

    def sync_with_db_faces(self, db_faces: list[Any]) -> None:
        """Sync known encodings directly from PostgreSQL database models."""
        self._known_encodings = []
        for face in db_faces:
            if face.encoding_json:
                try:
                    encoding = json.loads(face.encoding_json)
                    self._known_encodings.append(
                        FaceEncoding(
                            encoding=encoding,
                            name=face.name,
                            role=face.role or "user",
                        )
                    )
                except Exception as e:
                    print(f"Error parsing encoding for {face.name}: {e}")
        print(f"Loaded {len(self._known_encodings)} known faces from database (Roles: {[(fe.name, fe.role) for fe in self._known_encodings]})")

    def add_known_face(self, name: str, encoding: list[float], role: str = "user") -> None:
        """Add or update a known face encoding in memory cache."""
        display_name = name.strip().title()
        role_clean = role.strip().lower() if role else "user"

        # Remove existing if any
        self._known_encodings = [
            fe for fe in self._known_encodings if fe.name.lower() != display_name.lower()
        ]
        self._known_encodings.append(
            FaceEncoding(encoding=encoding, name=display_name, role=role_clean)
        )

    def delete_face(self, name: str) -> bool:
        """Delete a face from memory cache."""
        clean_name = name.strip().lower()
        initial_len = len(self._known_encodings)
        self._known_encodings = [
            fe for fe in self._known_encodings if fe.name.lower() != clean_name
        ]
        return len(self._known_encodings) < initial_len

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
        Compare a face encoding against known faces in database cache.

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

    def register_face(
        self, name: str, bgr_image: np.ndarray, role: str = "user"
    ) -> tuple[bool, Optional[list[float]]]:
        """
        Extract 128-d face encoding from in-memory image buffer.
        Does not save images to folder; persists in memory and returns encoding for DB storage.

        Returns:
            (success, encoding_list)
        """
        clean_name = name.strip()
        if not clean_name:
            return False, None

        rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        face_locations = self.detect_faces(rgb_image)

        if not face_locations:
            return False, None

        encodings = self.encode_face(rgb_image)
        if not encodings:
            return False, None

        encoding_list = encodings[0].tolist()

        # Update in-memory cache directly
        self.add_known_face(clean_name, encoding_list, role=role)
        return True, encoding_list


# Factory function for dependency injection
_face_service: FaceRecognitionService | None = None


def get_face_service() -> FaceRecognitionService:
    """Get or create the face recognition service singleton."""
    global _face_service
    if _face_service is None:
        _face_service = FaceRecognitionService()
    return _face_service