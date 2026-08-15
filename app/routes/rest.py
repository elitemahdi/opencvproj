"""REST API routes - health check and face registration."""
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from app.deps import FaceServiceDep, SettingsDep
from app.models import HealthResponse, RegisterPersonRequest, RegisterPersonResponse
from app.services import FaceRecognitionService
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


@router.post("/register-person", response_model=RegisterPersonResponse)
async def register_person(
    name: str = Form(...),
    file: UploadFile = File(...),
    face_service: FaceRecognitionService = FaceServiceDep,
):
    """
    Register a new authorized person.

    Expects multipart/form-data with:
    - name: Person's name
    - file: Image file containing the person's face
    """
    # Validate name
    clean_name = name.strip().lower().replace(" ", "_")
    if not clean_name:
        raise HTTPException(status_code=400, detail="Name field cannot be empty.")

    # Read and decode image
    contents = await file.read()
    import numpy as np
    import cv2

    nparr = np.frombuffer(contents, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid image file uploaded.")

    # Try to register the face
    success = face_service.register_face(name, frame)

    if not success:
        raise HTTPException(
            status_code=400, detail="No face detected in the image. Please try again."
        )

    return RegisterPersonResponse(
        status="success",
        message=f"Registered {name}!",
        name=name,
    )