"""Pydantic data models / schemas for API contracts."""
from typing import Annotated, Literal

from pydantic import BaseModel, Field


# ==================== Request/Response Models ====================


class HealthResponse(BaseModel):
    """Health check response."""

    status: Literal["ok", "degraded"] = "ok"
    version: str
    device: str


class RegisterPersonRequest(BaseModel):
    """Request to register a new authorized person."""

    name: str = Field(..., min_length=1, max_length=100)


class RegisterPersonResponse(BaseModel):
    """Response after registering a person."""

    status: Literal["success", "error"]
    message: str
    name: str


class FrameMessage(BaseModel):
    """WebSocket message containing a base64-encoded frame."""

    frame: str  # base64 encoded image


class Detection(BaseModel):
    """Single person detection result."""

    box: list[int]  # [left, top, right, bottom]
    frame_size: list[int]  # [width, height]
    is_authorized: bool
    is_alert: bool
    status: str
    name: str | None = None


class StreamResponse(BaseModel):
    """WebSocket response with detection results."""

    camera_id: str
    alert: bool
    message: str
    detections: list[Detection]
    unauthorized_zone: list[list[int]]
    restricted_zone: list[list[int]]


# ==================== Internal Domain Models ====================


class FaceEncoding(BaseModel):
    """Face encoding with associated metadata."""

    encoding: list[float]
    name: str


class PersonDetection(BaseModel):
    """Internal representation of a detected person."""

    box: tuple[int, int, int, int]  # left, top, right, bottom
    face_box: tuple[int, int, int, int] | None = None
    center_point: tuple[int, int]
    encoding: list[float] | None = None
    is_authorized: bool = False
    name: str = "Unknown Intruder"
    is_alert: bool = False
    status: str = ""

    class Config:
        arbitrary_types_allowed = True


class CameraState(BaseModel):
    """Runtime state for a camera stream."""

    class Config:
        arbitrary_types_allowed = True