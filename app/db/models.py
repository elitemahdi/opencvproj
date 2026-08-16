"""Database models for security events and violations."""
from datetime import datetime
from enum import Enum as PyEnum
from typing import Optional

from sqlalchemy import DateTime, Enum, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Base class for all database models."""
    pass


class EventType(PyEnum):
    """Types of security events."""
    ZONE_BREACH = "zone_breach"
    UNAUTHORIZED_ENTRY = "unauthorized_entry"
    ADMIN_VIOLATION = "admin_violation"
    PERSON_DETECTED = "person_detected"
    FACE_REGISTERED = "face_registered"
    SYSTEM_START = "system_start"
    SYSTEM_STOP = "system_stop"


class ZoneType(PyEnum):
    """Zone security types."""
    BANNED = "banned"          # Strictly no entry for anyone
    SECURED = "secured"        # Only registered persons (user or admin)
    ADMIN = "admin"            # Only admins can enter
    # Backward compatibility aliases
    UNAUTHORIZED = "unauthorized_zone"
    RESTRICTED = "restricted_zone"


class SecurityEvent(Base):
    """Security event log entry."""
    __tablename__ = "security_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    camera_id: Mapped[str] = mapped_column(String(100), index=True, nullable=False)
    event_type: Mapped[EventType] = mapped_column(Enum(EventType), index=True, nullable=False)
    zone_type: Mapped[Optional[ZoneType]] = mapped_column(Enum(ZoneType), nullable=True)
    zone_name: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    person_name: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    person_role: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    is_authorized: Mapped[bool] = mapped_column(default=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    frame_width: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    frame_height: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    detection_box: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)  # JSON: [x1, y1, x2, y2]
    center_point: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)  # JSON: [x, y]
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), 
        default=datetime.utcnow, 
        index=True,
        nullable=False
    )

    # Indexes for common queries
    __table_args__ = (
        Index("ix_security_events_camera_created", "camera_id", "created_at"),
        Index("ix_security_events_type_created", "event_type", "created_at"),
        Index("ix_security_events_person_created", "person_name", "created_at"),
    )

    def __repr__(self) -> str:
        return f"<SecurityEvent(id={self.id}, type={self.event_type}, camera={self.camera_id})>"


class RegisteredFace(Base):
    """Registered face metadata and user account."""
    __tablename__ = "registered_faces"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(200), unique=True, index=True, nullable=False)
    role: Mapped[str] = mapped_column(String(50), default="user", nullable=False)  # "user" or "admin"
    image_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    encoding_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)  # JSON array of floats (128-d)
    registered_by: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), 
        default=datetime.utcnow, 
        nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), 
        default=datetime.utcnow, 
        onupdate=datetime.utcnow,
        nullable=False
    )

    def __repr__(self) -> str:
        return f"<RegisteredFace(id={self.id}, name={self.name}, role={self.role})>"


class ZoneConfiguration(Base):
    """Zone configuration per camera."""
    __tablename__ = "zone_configurations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    camera_id: Mapped[str] = mapped_column(String(100), index=True, nullable=False)
    zone_name: Mapped[str] = mapped_column(String(100), default="Zone", nullable=False)
    zone_type: Mapped[ZoneType] = mapped_column(Enum(ZoneType), nullable=False)
    polygon_json: Mapped[str] = mapped_column(Text, nullable=False)  # JSON array of [[x, y], ...]
    frame_width: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    frame_height: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), 
        default=datetime.utcnow, 
        nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), 
        default=datetime.utcnow, 
        onupdate=datetime.utcnow,
        nullable=False
    )

    __table_args__ = (
        Index("ix_zone_config_camera", "camera_id"),
    )

    def __repr__(self) -> str:
        return f"<ZoneConfiguration(id={self.id}, camera={self.camera_id}, name={self.zone_name}, type={self.zone_type})>"