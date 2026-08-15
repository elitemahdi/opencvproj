"""Face detection service - encapsulates face recognition logic."""
import json
import numpy as np
from typing import Any

from app.config import get_settings
from app.db import get_db_session
from app.db.service import DatabaseService
from app.models import PersonDetection


class FaceDetectionService:
    """Service for managing face detection and recognition."""

    def __init__(self):
        """Initialize the face detection service."""
        settings = get_settings()
        self.face_tolerance = settings.face_tolerance
        self.face_model = settings.face_model

    def check_authorization(
        self,
        detections: list[PersonDetection],
        authorized_status: dict[int, tuple[bool, str]],
    ) -> tuple[list[PersonDetection], list[str]]:
        """
        Check face authorization status and update detection labels.

        Args:
            detections: List of person detections
            authorized_status: Dict mapping detection index -> (is_authorized, name)

        Returns:
            (updated_detections, alert_messages)
        """
        alert_messages = []

        for i, detection in enumerate(detections):
            is_authorized, name = authorized_status.get(i, (False, "Unknown Intruder"))
            detection.is_authorized = is_authorized
            detection.name = name

            if is_authorized:
                detection.status = f"Authorized: {name}"
            else:
                detection.status = f"ALERT: Unknown Intruder"
                alert_messages.append(f"ALERT: Unknown person detected - {name}")

        return detections, alert_messages


# Factory function for dependency injection
_face_detection_service: FaceDetectionService | None = None


def get_face_detection_service() -> FaceDetectionService:
    """Get or create the face detection service singleton."""
    global _face_detection_service
    if _face_detection_service is None:
        _face_detection_service = FaceDetectionService()
    return _face_detection_service