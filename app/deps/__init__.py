"""FastAPI dependency injection providers."""
from fastapi import Depends

from app.config import Settings, get_settings
from app.db.service import DatabaseService, get_database_service
from app.services import (
    FaceRecognitionService,
    YOLOPoseService,
    FaceDetectionService,
    HeatmapService,
    get_face_service,
    get_yolo_service,
    get_face_detection_service,
    get_heatmap_service,
)

# Re-export
__all__ = [
    "get_settings",
    "get_face_service",
    "get_yolo_service",
    "get_face_detection_service",
    "get_heatmap_service",
    "get_database_service",
    "Settings",
    "FaceRecognitionService",
    "YOLOPoseService",
    "FaceDetectionService",
    "HeatmapService",
    "DatabaseService",
    "SettingsDep",
    "FaceServiceDep",
    "YoloServiceDep",
    "FaceDetectionServiceDep",
    "HeatmapServiceDep",
    "DatabaseServiceDep",
]

# Type-annotated dependencies for easy use in routes
SettingsDep = Depends(get_settings)
FaceServiceDep = Depends(get_face_service)
YoloServiceDep = Depends(get_yolo_service)
FaceDetectionServiceDep = Depends(get_face_detection_service)
HeatmapServiceDep = Depends(get_heatmap_service)
DatabaseServiceDep = Depends(get_database_service)