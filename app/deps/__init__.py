"""FastAPI dependency injection providers."""
from fastapi import Depends

from app.config import Settings, get_settings
from app.db.service import DatabaseService, get_database_service
from app.services import (
    FaceRecognitionService,
    YOLOPoseService,
    FaceDetectionService,
    MovementService,
    get_face_service,
    get_yolo_service,
    get_face_detection_service,
    get_movement_service,
)

# Re-export
__all__ = [
    "get_settings",
    "get_face_service",
    "get_yolo_service",
    "get_face_detection_service",
    "get_movement_service",
    "get_database_service",
    "Settings",
    "FaceRecognitionService",
    "YOLOPoseService",
    "FaceDetectionService",
    "MovementService",
    "DatabaseService",
    "SettingsDep",
    "FaceServiceDep",
    "YoloServiceDep",
    "FaceDetectionServiceDep",
    "MovementServiceDep",
    "DatabaseServiceDep",
]

# Type-annotated dependencies for easy use in routes
SettingsDep = Depends(get_settings)
FaceServiceDep = Depends(get_face_service)
YoloServiceDep = Depends(get_yolo_service)
FaceDetectionServiceDep = Depends(get_face_detection_service)
MovementServiceDep = Depends(get_movement_service)
DatabaseServiceDep = Depends(get_database_service)