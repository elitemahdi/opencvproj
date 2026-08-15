"""FastAPI dependency injection providers."""
from fastapi import Depends

from app.config import Settings, get_settings
from app.services import (
    FaceRecognitionService,
    YOLOPoseService,
    FaceDetectionService,
    get_face_service,
    get_yolo_service,
    get_face_detection_service,
)

# Re-export config
__all__ = [
    "get_settings",
    "get_face_service",
    "get_yolo_service",
    "get_face_detection_service",
    "Settings",
    "FaceRecognitionService",
    "YOLOPoseService",
    "FaceDetectionService",
]

# Type-annotated dependencies for easy use in routes
SettingsDep = Depends(get_settings)
FaceServiceDep = Depends(get_face_service)
YoloServiceDep = Depends(get_yolo_service)
FaceDetectionServiceDep = Depends(get_face_detection_service)