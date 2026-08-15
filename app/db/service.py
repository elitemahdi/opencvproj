"""Database service for logging security events and managing data."""
import json
from datetime import datetime
from typing import Optional

from fastapi import Depends
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db import get_db_session
from app.db.models import (
    Base,
    EventType,
    RegisteredFace,
    SecurityEvent,
    ZoneConfiguration,
    ZoneType as DBZoneType,
)


class DatabaseService:
    """Service for database operations."""

    def __init__(self, session: AsyncSession):
        self.session = session

    # --- Security Events ---

    async def log_zone_breach(
        self,
        camera_id: str,
        zone_type: str,  # "unauthorized_zone" or "restricted_zone"
        person_name: str,
        is_authorized: bool,
        frame_size: tuple[int, int],
        detection_box: list[int],
        center_point: tuple[int, int],
        description: str,
    ) -> SecurityEvent:
        """Log a zone breach event."""
        if zone_type == "restricted_zone":
            event_type = EventType.ZONE_BREACH
            db_zone_type = DBZoneType.RESTRICTED
        else:
            event_type = EventType.UNAUTHORIZED_ENTRY
            db_zone_type = DBZoneType.UNAUTHORIZED

        event = SecurityEvent(
            camera_id=camera_id,
            event_type=event_type,
            zone_type=db_zone_type,
            person_name=person_name,
            is_authorized=is_authorized,
            description=description,
            frame_width=frame_size[0],
            frame_height=frame_size[1],
            detection_box=json.dumps(detection_box),
            center_point=json.dumps(list(center_point)),
        )

        self.session.add(event)
        await self.session.commit()
        await self.session.refresh(event)
        return event

    async def log_person_detected(
        self,
        camera_id: str,
        person_name: str,
        is_authorized: bool,
        frame_size: tuple[int, int],
        detection_box: list[int],
        center_point: tuple[int, int],
    ) -> SecurityEvent:
        """Log a person detection event."""
        event = SecurityEvent(
            camera_id=camera_id,
            event_type=EventType.PERSON_DETECTED,
            zone_type=None,
            person_name=person_name,
            is_authorized=is_authorized,
            description=f"Person detected: {person_name} ({'authorized' if is_authorized else 'unauthorized'})",
            frame_width=frame_size[0],
            frame_height=frame_size[1],
            detection_box=json.dumps(detection_box),
            center_point=json.dumps(list(center_point)),
        )

        self.session.add(event)
        await self.session.commit()
        await self.session.refresh(event)
        return event

    async def log_face_registered(self, name: str, image_filename: str) -> SecurityEvent:
        """Log a face registration event."""
        event = SecurityEvent(
            camera_id="system",
            event_type=EventType.FACE_REGISTERED,
            zone_type=None,
            person_name=name,
            is_authorized=True,
            description=f"New face registered: {name}",
            detection_box=None,
            center_point=None,
        )

        self.session.add(event)
        await self.session.commit()
        await self.session.refresh(event)
        return event

    async def log_system_start(self) -> SecurityEvent:
        """Log system startup."""
        event = SecurityEvent(
            camera_id="system",
            event_type=EventType.SYSTEM_START,
            zone_type=None,
            person_name=None,
            is_authorized=True,
            description="Security system started",
            detection_box=None,
            center_point=None,
        )

        self.session.add(event)
        await self.session.commit()
        await self.session.refresh(event)
        return event

    async def log_system_stop(self) -> SecurityEvent:
        """Log system shutdown."""
        event = SecurityEvent(
            camera_id="system",
            event_type=EventType.SYSTEM_STOP,
            zone_type=None,
            person_name=None,
            is_authorized=True,
            description="Security system stopped",
            detection_box=None,
            center_point=None,
        )

        self.session.add(event)
        await self.session.commit()
        await self.session.refresh(event)
        return event

    async def get_recent_events(
        self,
        camera_id: Optional[str] = None,
        event_type: Optional[EventType] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[SecurityEvent]:
        """Get recent security events."""
        query = select(SecurityEvent).order_by(SecurityEvent.created_at.desc())

        if camera_id:
            query = query.where(SecurityEvent.camera_id == camera_id)
        if event_type:
            query = query.where(SecurityEvent.event_type == event_type)

        query = query.limit(limit).offset(offset)
        result = await self.session.execute(query)
        return result.scalars().all()

    # --- Registered Faces ---

    async def register_face(
        self,
        name: str,
        image_filename: str,
        encoding: Optional[list[float]] = None,
        registered_by: Optional[str] = None,
    ) -> RegisteredFace:
        """Register a new face."""
        face = RegisteredFace(
            name=name,
            image_filename=image_filename,
            encoding_json=json.dumps(encoding) if encoding else None,
            registered_by=registered_by,
        )

        self.session.add(face)
        await self.session.commit()
        await self.session.refresh(face)
        return face

    async def get_registered_face(self, name: str) -> Optional[RegisteredFace]:
        """Get a registered face by name."""
        result = await self.session.execute(
            select(RegisteredFace).where(RegisteredFace.name == name)
        )
        return result.scalar_one_or_none()

    async def get_all_registered_faces(self) -> list[RegisteredFace]:
        """Get all registered faces."""
        result = await self.session.execute(select(RegisteredFace))
        return result.scalars().all()

    async def delete_registered_face(self, name: str) -> bool:
        """Delete a registered face."""
        face = await self.get_registered_face(name)
        if face:
            await self.session.delete(face)
            await self.session.commit()
            return True
        return False

    # --- Zone Configurations ---

    async def save_zone_config(
        self,
        camera_id: str,
        zone_type: str,
        polygon: list[list[int]],
        frame_size: tuple[int, int],
    ) -> ZoneConfiguration:
        """Save or update zone configuration."""
        db_zone_type = DBZoneType.RESTRICTED if zone_type == "restricted_zone" else DBZoneType.UNAUTHORIZED

        # Check if exists
        result = await self.session.execute(
            select(ZoneConfiguration).where(
                ZoneConfiguration.camera_id == camera_id,
                ZoneConfiguration.zone_type == db_zone_type,
            )
        )
        zone = result.scalar_one_or_none()

        if zone:
            zone.polygon_json = json.dumps(polygon)
            zone.frame_width = frame_size[0]
            zone.frame_height = frame_size[1]
            zone.updated_at = datetime.utcnow()
        else:
            zone = ZoneConfiguration(
                camera_id=camera_id,
                zone_type=db_zone_type,
                polygon_json=json.dumps(polygon),
                frame_width=frame_size[0],
                frame_height=frame_size[1],
            )
            self.session.add(zone)

        await self.session.commit()
        await self.session.refresh(zone)
        return zone

    async def get_zone_config(
        self, camera_id: str, zone_type: str
    ) -> Optional[ZoneConfiguration]:
        """Get zone configuration."""
        db_zone_type = DBZoneType.RESTRICTED if zone_type == "restricted_zone" else DBZoneType.UNAUTHORIZED
        result = await self.session.execute(
            select(ZoneConfiguration).where(
                ZoneConfiguration.camera_id == camera_id,
                ZoneConfiguration.zone_type == db_zone_type,
            )
        )
        return result.scalar_one_or_none()

    async def get_all_zone_configs(self, camera_id: str) -> list[ZoneConfiguration]:
        """Get all zone configurations for a camera."""
        result = await self.session.execute(
            select(ZoneConfiguration).where(ZoneConfiguration.camera_id == camera_id)
        )
        return result.scalars().all()


# Dependency for FastAPI
async def get_database_service(session: AsyncSession = Depends(get_db_session)) -> DatabaseService:
    """FastAPI dependency for database service."""
    return DatabaseService(session)