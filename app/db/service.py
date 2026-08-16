"""Database service for logging security events and managing data."""
import json
from datetime import datetime
from typing import Optional

from fastapi import Depends
from sqlalchemy import delete, select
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


def _map_zone_type(zone_type_str: str) -> DBZoneType:
    """Map string zone type to DBZoneType enum."""
    clean = zone_type_str.lower().strip()
    if clean in ("banned", "restricted_zone", "restricted"):
        return DBZoneType.BANNED
    elif clean in ("secured", "unauthorized_zone", "unauthorized"):
        return DBZoneType.SECURED
    elif clean in ("admin", "admin_zone"):
        return DBZoneType.ADMIN
    return DBZoneType.BANNED


class DatabaseService:
    """Service for database operations."""

    def __init__(self, session: AsyncSession):
        self.session = session

    # --- Security Events ---

    async def log_zone_breach(
        self,
        camera_id: str,
        zone_type: str,
        zone_name: str,
        person_name: str,
        person_role: Optional[str],
        is_authorized: bool,
        frame_size: tuple[int, int],
        detection_box: list[int],
        center_point: tuple[int, int],
        description: str,
    ) -> SecurityEvent:
        """Log a zone breach event."""
        db_zone_type = _map_zone_type(zone_type)

        if db_zone_type == DBZoneType.ADMIN:
            event_type = EventType.ADMIN_VIOLATION
        elif db_zone_type == DBZoneType.BANNED:
            event_type = EventType.ZONE_BREACH
        else:
            event_type = EventType.UNAUTHORIZED_ENTRY

        event = SecurityEvent(
            camera_id=camera_id,
            event_type=event_type,
            zone_type=db_zone_type,
            zone_name=zone_name,
            person_name=person_name,
            person_role=person_role,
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
        person_role: Optional[str],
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
            zone_name=None,
            person_name=person_name,
            person_role=person_role,
            is_authorized=is_authorized,
            description=f"Person detected: {person_name} (Role: {person_role or 'Unknown'})",
            frame_width=frame_size[0],
            frame_height=frame_size[1],
            detection_box=json.dumps(detection_box),
            center_point=json.dumps(list(center_point)),
        )

        self.session.add(event)
        await self.session.commit()
        await self.session.refresh(event)
        return event

    async def log_face_registered(self, name: str, role: str, image_filename: str) -> SecurityEvent:
        """Log a face registration event."""
        event = SecurityEvent(
            camera_id="system",
            event_type=EventType.FACE_REGISTERED,
            zone_type=None,
            zone_name=None,
            person_name=name,
            person_role=role,
            is_authorized=True,
            description=f"New face registered: {name} (Role: {role})",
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
            zone_name=None,
            person_name=None,
            person_role=None,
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
            zone_name=None,
            person_name=None,
            person_role=None,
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
        return list(result.scalars().all())

    # --- Registered Faces / Users ---

    async def register_face(
        self,
        name: str,
        image_filename: str,
        role: str = "user",
        encoding: Optional[list[float]] = None,
        registered_by: Optional[str] = None,
    ) -> RegisteredFace:
        """Register a new face or update existing person."""
        existing = await self.get_registered_face(name)
        if existing:
            existing.image_filename = image_filename
            existing.role = role
            if encoding:
                existing.encoding_json = json.dumps(encoding)
            if registered_by:
                existing.registered_by = registered_by
            existing.updated_at = datetime.utcnow()
            await self.session.commit()
            await self.session.refresh(existing)
            return existing

        face = RegisteredFace(
            name=name,
            role=role,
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
        result = await self.session.execute(
            select(RegisteredFace).order_by(RegisteredFace.name.asc())
        )
        return list(result.scalars().all())

    async def delete_registered_face(self, name: str) -> bool:
        """Delete a registered face."""
        face = await self.get_registered_face(name)
        if face:
            await self.session.delete(face)
            await self.session.commit()
            return True
        return False

    # --- Zone Configurations ---

    async def save_zone(
        self,
        camera_id: str,
        zone_name: str,
        zone_type: str,
        polygon: list[list[float]],
        frame_size: Optional[tuple[int, int]] = None,
        zone_id: Optional[int] = None,
    ) -> ZoneConfiguration:
        """Save or update a zone configuration."""
        db_zone_type = _map_zone_type(zone_type)

        zone = None
        if zone_id is not None:
            result = await self.session.execute(
                select(ZoneConfiguration).where(
                    ZoneConfiguration.id == zone_id,
                    ZoneConfiguration.camera_id == camera_id,
                )
            )
            zone = result.scalar_one_or_none()

        if zone:
            zone.zone_name = zone_name
            zone.zone_type = db_zone_type
            zone.polygon_json = json.dumps(polygon)
            if frame_size:
                zone.frame_width = frame_size[0]
                zone.frame_height = frame_size[1]
            zone.updated_at = datetime.utcnow()
        else:
            zone = ZoneConfiguration(
                camera_id=camera_id,
                zone_name=zone_name,
                zone_type=db_zone_type,
                polygon_json=json.dumps(polygon),
                frame_width=frame_size[0] if frame_size else None,
                frame_height=frame_size[1] if frame_size else None,
            )
            self.session.add(zone)

        await self.session.commit()
        await self.session.refresh(zone)
        return zone

    async def get_zones_by_camera(self, camera_id: str) -> list[ZoneConfiguration]:
        """Get all zone configurations for a camera."""
        result = await self.session.execute(
            select(ZoneConfiguration).where(ZoneConfiguration.camera_id == camera_id).order_by(ZoneConfiguration.id.asc())
        )
        return list(result.scalars().all())

    async def delete_zone(self, camera_id: str, zone_id: int) -> bool:
        """Delete a single zone by ID for a camera."""
        result = await self.session.execute(
            select(ZoneConfiguration).where(
                ZoneConfiguration.id == zone_id,
                ZoneConfiguration.camera_id == camera_id,
            )
        )
        zone = result.scalar_one_or_none()
        if zone:
            await self.session.delete(zone)
            await self.session.commit()
            return True
        return False

    async def clear_zones_by_camera(self, camera_id: str) -> int:
        """Clear all zones for a camera."""
        result = await self.session.execute(
            delete(ZoneConfiguration).where(ZoneConfiguration.camera_id == camera_id)
        )
        await self.session.commit()
        return result.rowcount

    async def sync_camera_zones(
        self,
        camera_id: str,
        zones_data: list[dict],
        frame_size: Optional[tuple[int, int]] = None,
    ) -> list[ZoneConfiguration]:
        """Replace all camera zones with new set."""
        await self.clear_zones_by_camera(camera_id)
        created_zones = []
        for zd in zones_data:
            zone_name = zd.get("zone_name", "Zone")
            zone_type = zd.get("zone_type", "banned")
            polygon = zd.get("polygon", [])
            if polygon and len(polygon) >= 3:
                z = ZoneConfiguration(
                    camera_id=camera_id,
                    zone_name=zone_name,
                    zone_type=_map_zone_type(zone_type),
                    polygon_json=json.dumps(polygon),
                    frame_width=frame_size[0] if frame_size else None,
                    frame_height=frame_size[1] if frame_size else None,
                )
                self.session.add(z)
                created_zones.append(z)

        await self.session.commit()
        for z in created_zones:
            await self.session.refresh(z)
        return created_zones


# Dependency for FastAPI
async def get_database_service(session: AsyncSession = Depends(get_db_session)) -> DatabaseService:
    """FastAPI dependency for database service."""
    return DatabaseService(session)