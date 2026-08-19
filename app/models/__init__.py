"""Pydantic data models / schemas for API contracts."""
from __future__ import annotations
from datetime import datetime
from typing import Annotated, Literal, Optional
from pydantic import BaseModel, Field


# ==================== Enums and Literals ====================

UserRole = Literal["user", "admin"]
ZoneTypeStr = Literal["banned", "secured", "admin", "unauthorized_zone", "restricted_zone"]


# ==================== Request/Response Models ====================


class HealthResponse(BaseModel):
    """Health check response."""

    status: Literal["ok", "degraded"] = "ok"
    version: str
    device: str


class RegisterPersonRequest(BaseModel):
    """Request to register a new authorized person."""

    name: str = Field(..., min_length=1, max_length=100)
    role: UserRole = Field(default="user")


class RegisterPersonResponse(BaseModel):
    """Response after registering a person."""

    status: Literal["success", "error"]
    message: str
    name: str
    role: str = "user"


class PersonInfo(BaseModel):
    """Registered person information."""

    id: int
    name: str
    role: str
    image_filename: str
    created_at: Optional[datetime] = None


class ZoneModel(BaseModel):
    """Security zone configuration."""

    id: Optional[int] = None
    camera_id: str = "cam_mobile_01"
    zone_name: str = "Security Zone"
    zone_type: str = "banned"  # banned, secured, admin
    polygon: list[list[float]]  # [[x, y], ...] normalized 0.0-1.0 or pixel coordinates
    frame_width: Optional[int] = None
    frame_height: Optional[int] = None


class ZoneCreateRequest(BaseModel):
    """Request to create or update a zone."""

    zone_name: str = Field(default="Security Zone", min_length=1, max_length=100)
    zone_type: str = Field(default="banned")  # banned, secured, admin
    polygon: list[list[float]] = Field(..., min_length=3)
    frame_width: Optional[int] = None
    frame_height: Optional[int] = None


class ZoneListResponse(BaseModel):
    """Response containing list of zones."""

    camera_id: str
    zones: list[ZoneModel]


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
    role: str | None = None  # "admin", "user", None
    in_zones: list[str] = []  # list of zone names person is inside


class StreamResponse(BaseModel):
    """WebSocket response with detection results and active zones."""

    camera_id: str
    alert: bool
    message: str
    detections: list[Detection]
    zones: list[ZoneModel] = []
    heatmap: Optional[HeatmapData] = None
    # Legacy fields for backward compatibility
    unauthorized_zone: list[list[int]] = []
    restricted_zone: list[list[int]] = []


# ==================== Heatmap Models ====================


class HeatmapData(BaseModel):
    """Heatmap data for transmission."""

    camera_id: str
    enabled: bool = True
    frame_width: int
    frame_height: int
    heatmap: list[float] = []  # Flattened, downsampled heatmap values
    scale_factor: int = 1  # Downsample factor used
    max_intensity: float = 0.0


class HeatmapBackgroundRequest(BaseModel):
    """Request to set heatmap background image."""

    camera_id: str
    frame: str  # base64 encoded image


class HeatmapBackgroundResponse(BaseModel):
    """Response for heatmap background operations."""

    status: str  # "success" or "error"
    message: str
    camera_id: str
    frame_width: int
    frame_height: int


class HeatmapControlRequest(BaseModel):
    """Request to control heatmap (enable/disable/reset)."""

    camera_id: str
    action: str  # "enable", "disable", "reset"


# ==================== Internal Domain Models ====================


class FaceEncoding(BaseModel):
    """Face encoding with associated metadata and role."""

    encoding: list[float]
    name: str
    role: str = "user"


class PersonDetection(BaseModel):
    """Internal representation of a detected person."""

    box: tuple[int, int, int, int]  # left, top, right, bottom
    face_box: tuple[int, int, int, int] | None = None
    center_point: tuple[int, int]
    encoding: list[float] | None = None
    is_authorized: bool = False
    name: str = "Unknown Intruder"
    role: str | None = None  # "admin", "user", or None
    in_zones: list[str] = []
    is_alert: bool = False
    status: str = ""

    class Config:
        arbitrary_types_allowed = True


class CameraState(BaseModel):
    """Runtime state for a camera stream."""

    zones: list[ZoneModel] = []

    class Config:
        arbitrary_types_allowed = True