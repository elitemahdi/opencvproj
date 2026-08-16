"""Face recognition service - encapsulates face encoding, recognition, and role management."""
import json
import os
from pathlib import Path
from typing import Any, Optional

import cv2
import face_recognition
import numpy as np

from app.config import get_settings
from app.models import FaceEncoding


class FaceRecognitionService:
    """Service for face encoding, recognition, and role management."""

    def __init__(self, faces_dir: Path | None = None, tolerance: float | None = None):
        """Initialize the face recognition service."""
        settings = get_settings()
        self.faces_dir = faces_dir or settings.faces_dir
        self.tolerance = tolerance or settings.face_tolerance
        self.face_model = settings.face_model
        self.metadata_file = self.faces_dir / "metadata.json"
        self._known_encodings: list[FaceEncoding] = []
        self._metadata: dict[str, dict] = {}  # name -> {"role": "...", "filename": "..."}
        self._load_metadata()
        self._load_encodings()

    def _load_metadata(self) -> None:
        """Load roles metadata from disk if available."""
        self.faces_dir.mkdir(parents=True, exist_ok=True)
        if self.metadata_file.exists():
            try:
                with open(self.metadata_file, "r", encoding="utf-8") as f:
                    self._metadata = json.load(f)
            except Exception as e:
                print(f"Warning: Failed to load face metadata: {e}")
                self._metadata = {}
        else:
            self._metadata = {}

    def _save_metadata(self) -> None:
        """Save roles metadata to disk."""
        try:
            self.faces_dir.mkdir(parents=True, exist_ok=True)
            with open(self.metadata_file, "w", encoding="utf-8") as f:
                json.dump(self._metadata, f, indent=2)
        except Exception as e:
            print(f"Warning: Failed to save face metadata: {e}")

    def _load_encodings(self) -> None:
        """Load all known face encodings from the faces directory."""
        self._known_encodings = []
        self.faces_dir.mkdir(parents=True, exist_ok=True)

        for filename in os.listdir(self.faces_dir):
            if filename == "metadata.json":
                continue
            if filename.lower().endswith((".jpg", ".jpeg", ".png")):
                filepath = self.faces_dir / filename
                try:
                    image = face_recognition.load_image_file(str(filepath))
                    face_encs = face_recognition.face_encodings(image)

                    if face_encs:
                        name = filepath.stem.replace("_", " ").title()
                        # Check role in metadata or default to user
                        meta = self._metadata.get(name.lower(), {})
                        role = meta.get("role", "user")
                        self._known_encodings.append(
                            FaceEncoding(encoding=face_encs[0].tolist(), name=name, role=role)
                        )
                except Exception as e:
                    print(f"Warning: Failed to load face from {filepath}: {e}")

        print(f"Loaded {len(self._known_encodings)} known faces (Roles: {[(fe.name, fe.role) for fe in self._known_encodings]})")

    def reload(self) -> None:
        """Reload encodings from disk."""
        self._load_metadata()
        self._load_encodings()

    def sync_with_db_faces(self, db_faces: list[Any]) -> None:
        """Sync known encodings directly from database models."""
        self._known_encodings = []
        for face in db_faces:
            if face.encoding_json:
                try:
                    encoding = json.loads(face.encoding_json)
                    self._known_encodings.append(
                        FaceEncoding(encoding=encoding, name=face.name, role=face.role or "user")
                    )
                    self._metadata[face.name.lower()] = {
                        "role": face.role or "user",
                        "filename": face.image_filename,
                    }
                except Exception as e:
                    print(f"Error parsing encoding for {face.name}: {e}")
        self._save_metadata()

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

    def register_face(
        self, name: str, bgr_image: np.ndarray, role: str = "user"
    ) -> tuple[bool, Optional[list[float]]]:
        """
        Register a new face from a BGR image.

        Returns:
            (success, encoding_list)
        """
        clean_name = name.strip().lower().replace(" ", "_")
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

        # Save image to disk
        filepath = self.faces_dir / f"{clean_name}.jpg"
        cv2.imwrite(str(filepath), bgr_image)

        # Update metadata
        display_name = name.strip().title()
        self._metadata[display_name.lower()] = {
            "role": role.lower().strip(),
            "filename": f"{clean_name}.jpg",
        }
        self._save_metadata()

        # Reload encodings
        self.reload()
        return True, encoding_list

    def delete_face(self, name: str) -> bool:
        """Delete face from storage and cache."""
        clean_name = name.strip().lower().replace(" ", "_")
        filepath = self.faces_dir / f"{clean_name}.jpg"
        if filepath.exists():
            filepath.unlink()

        display_name = name.strip().title()
        if display_name.lower() in self._metadata:
            del self._metadata[display_name.lower()]
            self._save_metadata()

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