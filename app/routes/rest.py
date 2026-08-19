"""REST API routes - health check, face registration, user management, zone configuration, and heatmap."""
import numpy as np
import cv2
from typing import Optional
from fastapi import APIRouter, Depends, File, Form, HTTPException, Response, UploadFile, status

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
    Saves to PostgreSQL database and updates face recognition in-memory cache.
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

    # Validate face and extract 128-d encoding (no file saved to disk)
    success, encoding = face_service.extract_encoding_from_bgr(frame)

    if not success:
        raise HTTPException(
            status_code=400,
            detail="No face detected in the image. Please make sure your face is clearly visible and try again.",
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
        await db_service.log_face_registered(
            name=clean_name.title(), role=role_clean, image_filename=image_filename
        )
        # Refresh in-memory cache from DB
        db_faces = await db_service.get_all_registered_faces()
        face_service.sync_with_db_faces(db_faces)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Database error: {e}")

    return RegisterPersonResponse(
        status="success",
        message=f"Successfully registered {clean_name.title()} with role: {role_clean.upper()}!",
        name=clean_name.title(),
        role=role_clean,
    )


@router.get("/persons", response_model=list[PersonInfo])
async def list_registered_persons(
    db_service: DatabaseService = DatabaseServiceDep,
):
    """Get all registered persons with their assigned roles."""
    try:
        db_faces = await db_service.get_all_registered_faces()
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
        raise HTTPException(status_code=503, detail=f"Database unavailable: {e}")


@router.delete("/persons/{name}")
async def delete_registered_person(
    name: str,
    face_service: FaceRecognitionService = FaceServiceDep,
    db_service: DatabaseService = DatabaseServiceDep,
):
    """Delete a registered person."""
    try:
        deleted = await db_service.delete_registered_face(name)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Person '{name}' not found.")
        # Refresh in-memory cache
        db_faces = await db_service.get_all_registered_faces()
        face_service.sync_with_db_faces(db_faces)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Database error: {e}")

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
            detail="Zone polygon must contain at least 3 points.",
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


# ==================== Heatmap ====================


from app.services.heatmap_service import get_heatmap_service, HeatmapService


@router.post("/cameras/{camera_id}/heatmap/background")
async def set_heatmap_background(
    camera_id: str,
    file: UploadFile = File(...),
):
    """
    Set the background reference image for the heatmap overlay.
    Send a JPEG frame captured from the camera.
    """
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid image file.")

    heatmap_svc = get_heatmap_service(camera_id)
    heatmap_svc.set_background(frame)
    return {"status": "success", "message": "Background image updated."}


@router.get("/cameras/{camera_id}/heatmap")
async def get_heatmap(camera_id: str):
    """
    Return the accumulated heatmap rendered over the background as a JPEG image.
    Poll this endpoint periodically to refresh the heatmap view.
    """
    heatmap_svc = get_heatmap_service(camera_id)
    jpeg_bytes = heatmap_svc.get_heatmap_overlay()
    return Response(content=jpeg_bytes, media_type="image/jpeg")


@router.post("/cameras/{camera_id}/heatmap/reset")
async def reset_heatmap(camera_id: str):
    """Reset the heatmap accumulator for a camera (keeps background)."""
    heatmap_svc = get_heatmap_service(camera_id)
    heatmap_svc.reset()
    return {"status": "success", "message": "Heatmap accumulator reset."}