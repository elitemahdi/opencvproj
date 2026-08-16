"""Face detection and zone breach evaluation service."""
import json
from typing import Any, Optional
import cv2
import numpy as np

from app.config import get_settings
from app.models import PersonDetection, ZoneModel


def is_detection_inside_zone(
    detection: PersonDetection,
    polygon: list[list[float]],
    frame_width: int,
    frame_height: int,
) -> bool:
    """
    Check if detection center point or face bounding box is inside the zone polygon.
    Supports both pixel coordinates and normalized (0.0 - 1.0) coordinates.
    """
    if not polygon or len(polygon) < 3:
        return False

    # Check if polygon is normalized (all points between 0.0 and 1.0)
    is_normalized = all(
        0.0 <= pt[0] <= 1.0 and 0.0 <= pt[1] <= 1.0
        for pt in polygon
    )

    if is_normalized:
        pts = [[float(pt[0]) * frame_width, float(pt[1]) * frame_height] for pt in polygon]
    else:
        pts = [[float(pt[0]), float(pt[1])] for pt in polygon]

    poly_np = np.array(pts, dtype=np.int32)

    # 1. Test face center point (matches the dot drawn in Flutter UI)
    cx, cy = detection.center_point
    if cv2.pointPolygonTest(poly_np, (float(cx), float(cy)), False) >= 0:
        return True

    # 2. Test face box center & corners for responsive zone boundary detection
    if detection.box:
        left, top, right, bottom = detection.box
        box_center = ((left + right) / 2.0, (top + bottom) / 2.0)
        if cv2.pointPolygonTest(poly_np, box_center, False) >= 0:
            return True

        corners = [
            (float(left), float(top)),
            (float(right), float(top)),
            (float(left), float(bottom)),
            (float(right), float(bottom)),
        ]
        for c in corners:
            if cv2.pointPolygonTest(poly_np, c, False) >= 0:
                return True

    return False


def is_point_inside_polygon(
    point: tuple[int, int],
    polygon: list[list[float]],
    frame_width: int,
    frame_height: int,
) -> bool:
    """Check if a single point (x, y) is inside a polygon."""
    if not polygon or len(polygon) < 3:
        return False

    is_normalized = all(
        0.0 <= pt[0] <= 1.0 and 0.0 <= pt[1] <= 1.0
        for pt in polygon
    )

    if is_normalized:
        pts = [[float(pt[0]) * frame_width, float(pt[1]) * frame_height] for pt in polygon]
    else:
        pts = [[float(pt[0]), float(pt[1])] for pt in polygon]

    poly_np = np.array(pts, dtype=np.int32)
    return cv2.pointPolygonTest(poly_np, (float(point[0]), float(point[1])), False) >= 0


def normalize_zone_type(zone_type_str: str) -> str:
    """Normalize zone type string to standard: banned, secured, admin."""
    clean = zone_type_str.lower().strip()
    if clean in ("banned", "restricted_zone", "restricted"):
        return "banned"
    elif clean in ("secured", "unauthorized_zone", "unauthorized"):
        return "secured"
    elif clean in ("admin", "admin_zone"):
        return "admin"
    return "banned"


class FaceDetectionService:
    """Service for managing face detection, role verification, and multi-zone security rules."""

    def __init__(self):
        """Initialize the face detection service."""
        settings = get_settings()
        self.face_tolerance = settings.face_tolerance
        self.face_model = settings.face_model

    def evaluate_detections_and_zones(
        self,
        detections: list[PersonDetection],
        person_identities: dict[int, tuple[bool, str, str]],  # idx -> (is_authorized, name, role)
        zones: list[ZoneModel],
        frame_width: int,
        frame_height: int,
    ) -> tuple[list[PersonDetection], list[str], bool]:
        """
        Evaluate detections against identity and all configured zones.

        Security Rules:
        1. BANNED Area: NO ONE can enter (alert for any person, known or unknown).
        2. SECURED Area: Only registered persons (user or admin) can enter (alert for unknown).
        3. ADMIN Area: Only admins can enter (alert for unknown and regular users).

        Returns:
            (updated_detections, alert_messages, overall_alert)
        """
        alert_messages: list[str] = []
        overall_alert = False

        for i, detection in enumerate(detections):
            is_authorized, name, role = person_identities.get(
                i, (False, "Unknown Intruder", "unknown")
            )
            detection.is_authorized = is_authorized
            detection.name = name
            detection.role = role

            person_alert = False
            in_zones_list: list[str] = []
            status_labels: list[str] = []

            # Check each configured zone
            for zone in zones:
                z_type = normalize_zone_type(zone.zone_type)
                z_name = zone.zone_name or f"{z_type.capitalize()} Area"

                is_in_zone = is_detection_inside_zone(
                    detection=detection,
                    polygon=zone.polygon,
                    frame_width=frame_width,
                    frame_height=frame_height,
                )

                if not is_in_zone:
                    continue

                in_zones_list.append(z_name)

                # RULE 1: BANNED AREA (NO ONE ALLOWED)
                if z_type == "banned":
                    person_alert = True
                    overall_alert = True
                    msg = f"BREACH! {name} entered Banned Area '{z_name}'"
                    alert_messages.append(msg)
                    status_labels.append(f"CRITICAL: {name} in Banned Area '{z_name}'")

                # RULE 2: SECURED AREA (REGISTERED USERS & ADMINS ALLOWED)
                elif z_type == "secured":
                    if not is_authorized:
                        person_alert = True
                        overall_alert = True
                        msg = f"UNAUTHORIZED: Unknown entered Secured Area '{z_name}'"
                        alert_messages.append(msg)
                        status_labels.append(f"ALERT: Unknown in Secured Area '{z_name}'")
                    else:
                        status_labels.append(f"Allowed: {name} in Secured Area")

                # RULE 3: ADMIN AREA (ONLY ADMINS ALLOWED)
                elif z_type == "admin":
                    if role != "admin":
                        person_alert = True
                        overall_alert = True
                        if is_authorized:
                            msg = f"ACCESS DENIED: {name} ({role.title()}) in Admin Area '{z_name}'"
                            alert_messages.append(msg)
                            status_labels.append(f"ACCESS DENIED: {name} (User) in Admin Area '{z_name}'")
                        else:
                            msg = f"UNAUTHORIZED: Unknown entered Admin Area '{z_name}'"
                            alert_messages.append(msg)
                            status_labels.append(f"ALERT: Unknown in Admin Area '{z_name}'")
                    else:
                        status_labels.append(f"Authorized: Admin {name} in Admin Area")

            # Default status if not inside any zone or no zone breach
            if not status_labels:
                if is_authorized:
                    detection.status = f"Authorized: {name} ({role.title()})"
                else:
                    detection.status = f"Unknown: {name}"
            else:
                detection.status = " | ".join(status_labels)

            detection.is_alert = person_alert
            detection.in_zones = in_zones_list

        return detections, alert_messages, overall_alert

    def check_authorization(
        self,
        detections: list[PersonDetection],
        authorized_status: dict[int, tuple[bool, str]],
    ) -> tuple[list[PersonDetection], list[str]]:
        """Legacy helper for simple authorization without zones."""
        alert_messages = []
        for i, detection in enumerate(detections):
            is_authorized, name = authorized_status.get(i, (False, "Unknown Intruder"))
            detection.is_authorized = is_authorized
            detection.name = name
            if is_authorized:
                detection.status = f"Authorized: {name}"
            else:
                detection.status = "ALERT: Unknown Intruder"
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