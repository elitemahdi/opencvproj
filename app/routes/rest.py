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


@router.get("/cameras/{camera_id}/zones", response_model=ZoneListResponse)
async def get_camera_zones(
    camera_id: str,
    db_service: DatabaseService = DatabaseServiceDep,
):
    """Get all configured security zones for a camera."""
    try:
        zones_db = await db_service.get_zones_by_camera(camera_id)
        zones_list = []
        for z in zones_db:
            try:
                poly = json.loads(z.polygon_json)
            except Exception:
                poly = []
            zones_list.append(
                ZoneModel(
                    id=z.id,
                    camera_id=z.camera_id,
                    zone_name=z.zone_name,
                    zone_type=z.zone_type.value if hasattr(z.zone_type, "value") else str(z.zone_type),
                    polygon=poly,
                    frame_width=z.frame_width,
                    frame_height=z.frame_height,
                )
            )
        return ZoneListResponse(camera_id=camera_id, zones=zones_list)
    except Exception as e:
        print(f"DB error fetching zones: {e}")
        return ZoneListResponse(camera_id=camera_id, zones=[])


@router.post("/cameras/{camera_id}/zones", response_model=ZoneModel)
async def create_or_update_zone(
    camera_id: str,
    zone_data: ZoneCreateRequest,
    db_service: DatabaseService = DatabaseServiceDep,
):
    """Create or update a security zone for a camera."""
    if len(zone_data.polygon) < 3:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Zone polygon must contain at least 3 points."
        )

    zone = await db_service.save_zone(
        camera_id=camera_id,
        zone_name=zone_data.zone_name,
        zone_type=zone_data.zone_type,
        polygon=zone_data.polygon,
        frame_size=(zone_data.frame_width or 0, zone_data.frame_height or 0) if zone_data.frame_width else None,
    )

    return ZoneModel(
        id=zone.id,
        camera_id=zone.camera_id,
        zone_name=zone.zone_name,
        zone_type=zone.zone_type.value if hasattr(zone.zone_type, "value") else str(zone.zone_type),
        polygon=json.loads(zone.polygon_json),
        frame_width=zone.frame_width,
        frame_height=zone.frame_height,
    )


@router.post("/cameras/{camera_id}/zones/sync", response_model=ZoneListResponse)
async def sync_camera_zones(
    camera_id: str,
    zones: list[ZoneCreateRequest],
    db_service: DatabaseService = DatabaseServiceDep,
):
    """Bulk synchronize / replace all zones for a camera."""
    zones_payload = [
        {
            "zone_name": z.zone_name,
            "zone_type": z.zone_type,
            "polygon": z.polygon,
        }
        for z in zones
    ]

    saved_zones = await db_service.sync_camera_zones(camera_id, zones_payload)

    return ZoneListResponse(
        camera_id=camera_id,
        zones=[
            ZoneModel(
                id=z.id,
                camera_id=z.camera_id,
                zone_name=z.zone_name,
                zone_type=z.zone_type.value if hasattr(z.zone_type, "value") else str(z.zone_type),
                polygon=json.loads(z.polygon_json),
                frame_width=z.frame_width,
                frame_height=z.frame_height,
            )
            for z in saved_zones
        ],
    )


@router.delete("/cameras/{camera_id}/zones/{zone_id}")
async def delete_camera_zone(
    camera_id: str,
    zone_id: int,
    db_service: DatabaseService = DatabaseServiceDep,
):
    """Delete a specific zone from a camera."""
    success = await db_service.delete_zone(camera_id, zone_id)
    if not success:
        raise HTTPException(status_code=404, detail="Zone not found")
    return {"status": "success", "message": f"Deleted zone {zone_id}"}


@router.delete("/cameras/{camera_id}/zones")
async def clear_all_camera_zones(
    camera_id: str,
    db_service: DatabaseService = DatabaseServiceDep,
):
    """Clear all configured zones for a camera."""
    count = await db_service.clear_zones_by_camera(camera_id)
    return {"status": "success", "message": f"Cleared {count} zones for camera {camera_id}"}