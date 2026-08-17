"""REST API routes - health check, face registration, user management, and zone configuration."""
import json
import numpy as np
import cv2
from typing import Optional
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from app.deps import FaceServiceDep, SettingsDep, DatabaseServiceDep
from app.models import (
    HealthResponse,
    PersonInfo,
    RegisterPersonResponse,
    ZoneCreateRequest,
    ZoneListResponse,
    ZoneModel,
)
from app.services import FaceRecognitionService
from app.db.service import DatabaseService
from app.config import Settings

router = APIRouter(prefix="/api", tags=["security"])


@router.get("/health", response_model=HealthResponse)
async def health_check(settings: Settings = SettingsDep):
    """Health check endpoint."""
    return HealthResponse(
        status="ok",
        version=settings.app_version,
        device=settings.get_device(),
    )


# ==================== User / Face Registration ====================


@router.post("/register-person", response_model=RegisterPersonResponse)
async def register_person(
    name: str = Form(...),
    role: str = Form("user"),
    file: UploadFile = File(...),
    face_service: FaceRecognitionService = FaceServiceDep,
    db_service: DatabaseService = DatabaseServiceDep,
):
    """
    Register a new person with name, role ('user' or 'admin'), and face photo.
    Saves to PostgreSQL database and updates face recognition model.
    """
    # Validate name
    clean_name = name.strip()
    if not clean_name:
        raise HTTPException(status_code=400, detail="Name field cannot be empty.")

    # Validate role
    role_clean = role.strip().lower()
    if role_clean not in ("user", "admin"):
        role_clean = "user"

    # Read and decode image
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid image file uploaded.")

    # Try to register the face and get 128-d encoding
    success, encoding = face_service.register_face(clean_name, frame, role=role_clean)

    if not success:
        raise HTTPException(
            status_code=400,
            detail="No face detected in the image. Please make sure your face is clearly visible and try again."
        )

    # Save to PostgreSQL database
    image_filename = f"{clean_name.lower().replace(' ', '_')}.jpg"
    try:
        await db_service.register_face(
            name=clean_name.title(),
            image_filename=image_filename,
            role=role_clean,
            encoding=encoding,
        )
        await db_service.log_face_registered(name=clean_name.title(), role=role_clean, image_filename=image_filename)
    except Exception as e:
        print(f"Database save warning (running in standalone/fallback mode): {e}")

    return RegisterPersonResponse(
        status="success",
        message=f"Successfully registered {clean_name.title()} with role: {role_clean.upper()}!",
        name=clean_name.title(),
        role=role_clean,
    )


@router.get("/persons", response_model=list[PersonInfo])
async def list_registered_persons(
    face_service: FaceRecognitionService = FaceServiceDep,
    db_service: DatabaseService = DatabaseServiceDep,
):
    """Get all registered persons with their assigned roles."""
    try:
        db_faces = await db_service.get_all_registered_faces()
        if db_faces:
            return [
                PersonInfo(
                    id=face.id,
                    name=face.name,
                    role=face.role or "user",
                    image_filename=face.image_filename,
                    created_at=face.created_at,
                )
                for face in db_faces
            ]
    except Exception as e:
        print(f"Warning fetching from DB: {e}")

    # Fallback to in-memory face service
    encodings, names, roles = face_service.get_known_encodings()
    return [
        PersonInfo(
            id=idx + 1,
            name=name,
            role=role,
            image_filename=f"{name.lower().replace(' ', '_')}.jpg",
        )
        for idx, (name, role) in enumerate(zip(names, roles))
    ]


@router.delete("/persons/{name}")
async def delete_registered_person(
    name: str,
    face_service: FaceRecognitionService = FaceServiceDep,
    db_service: DatabaseService = DatabaseServiceDep,
):
    """Delete a registered person."""
    try:
        await db_service.delete_registered_face(name)
    except Exception as e:
        print(f"Warning deleting from DB: {e}")

    face_service.delete_face(name)
    return {"status": "success", "message": f"Deleted person {name}"}


# ==================== Camera Zones Management ====================


from app.services.zone_storage import ZoneStorageService


@router.get("/cameras/{camera_id}/zones", response_model=ZoneListResponse)
async def get_camera_zones(camera_id: str):
    """Get all configured security zones for a camera."""
    zones = await ZoneStorageService.get_zones(camera_id)
    return ZoneListResponse(camera_id=camera_id, zones=zones)


@router.post("/cameras/{camera_id}/zones", response_model=ZoneModel)
async def create_or_update_zone(
    camera_id: str,
    zone_data: ZoneCreateRequest,
):
    """Create or update a security zone for a camera."""
    if len(zone_data.polygon) < 3:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Zone polygon must contain at least 3 points."
        )

    zone_obj = ZoneModel(
        camera_id=camera_id,
        zone_name=zone_data.zone_name,
        zone_type=zone_data.zone_type,
        polygon=zone_data.polygon,
        frame_width=zone_data.frame_width,
        frame_height=zone_data.frame_height,
    )

    saved_zone = await ZoneStorageService.add_or_update_zone(camera_id, zone_obj)
    return saved_zone


@router.post("/cameras/{camera_id}/zones/sync", response_model=ZoneListResponse)
async def sync_camera_zones(
    camera_id: str,
    zones: list[ZoneCreateRequest],
):
    """Bulk synchronize / replace all zones for a camera."""
    zones_models = [
        ZoneModel(
            camera_id=camera_id,
            zone_name=z.zone_name,
            zone_type=z.zone_type,
            polygon=z.polygon,
            frame_width=z.frame_width,
            frame_height=z.frame_height,
        )
        for z in zones
    ]

    saved_zones = await ZoneStorageService.sync_zones(camera_id, zones_models)
    return ZoneListResponse(camera_id=camera_id, zones=saved_zones)


@router.delete("/cameras/{camera_id}/zones/{zone_id}")
async def delete_camera_zone(camera_id: str, zone_id: int):
    """Delete a specific zone from a camera."""
    success = await ZoneStorageService.delete_zone(camera_id, zone_id)
    if not success:
        raise HTTPException(status_code=404, detail="Zone not found")
    return {"status": "success", "message": f"Deleted zone {zone_id}"}


@router.delete("/cameras/{camera_id}/zones")
async def clear_all_camera_zones(camera_id: str):
    """Clear all configured zones for a camera."""
    count = await ZoneStorageService.clear_zones(camera_id)
    return {"status": "success", "message": f"Cleared {count} zones for camera {camera_id}"}


# ==================== Heatmap Analytics ====================


from fastapi import Query, Response
from app.services.movement_service import get_movement_service


@router.get("/generate-heatmap")
async def generate_heatmap_api(
    camera_id: str = Query("cam_mobile_01", description="Camera identifier"),
    person_name: Optional[str] = Query(None, description="Filter by person name"),
    only_unauthorized: bool = Query(False, description="Filter only unauthorized intruders"),
    start_time: Optional[str] = Query(None, description="ISO-8601 start timestamp"),
    end_time: Optional[str] = Query(None, description="ISO-8601 end timestamp"),
    width: int = Query(640, ge=100, le=3840, description="Output image width"),
    height: int = Query(480, ge=100, le=2160, description="Output image height"),
):
    """Generate a 4-channel BGRA PNG spatial density heatmap."""
    movement_service = get_movement_service()
    png_bytes = await movement_service.generate_heatmap(
        camera_id=camera_id,
        person_name=person_name,
        only_unauthorized=only_unauthorized,
        start_time_str=start_time,
        end_time_str=end_time,
        width=width,
        height=height,
    )
    return Response(content=png_bytes, media_type="image/png")


# ==================== Camera Reference Frame / Background Snapshot ====================

from pathlib import Path

# In-memory cache for camera background snapshots
_reference_frames_cache: dict[str, bytes] = {}


@router.post("/cameras/{camera_id}/reference-frame")
async def save_camera_reference_frame(
    camera_id: str,
    file: UploadFile = File(...),
):
    """Save a background reference frame snapshot for a camera."""
    bytes_data = await file.read()
    if not bytes_data:
        raise HTTPException(status_code=400, detail="Empty image data")

    # Save to disk
    snapshot_dir = Path("camera_snapshots")
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    file_path = snapshot_dir / f"{camera_id}_reference.jpg"
    file_path.write_bytes(bytes_data)

    # Cache in memory
    _reference_frames_cache[camera_id] = bytes_data

    return {
        "status": "success",
        "message": f"Reference background frame saved for camera {camera_id}",
    }


@router.get("/cameras/{camera_id}/reference-frame")
async def get_camera_reference_frame(camera_id: str):
    """Get the background reference frame snapshot for a camera."""
    # 1. Check in-memory cache
    if camera_id in _reference_frames_cache:
        return Response(content=_reference_frames_cache[camera_id], media_type="image/jpeg")

    # 2. Check disk
    file_path = Path("camera_snapshots") / f"{camera_id}_reference.jpg"
    if file_path.exists():
        bytes_data = file_path.read_bytes()
        _reference_frames_cache[camera_id] = bytes_data
        return Response(content=bytes_data, media_type="image/jpeg")

    raise HTTPException(
        status_code=404,
        detail=f"No reference frame set for camera {camera_id}",
    )