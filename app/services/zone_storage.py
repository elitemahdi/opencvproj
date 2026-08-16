"""Zone storage service with in-memory caching, JSON file fallback, and optional PostgreSQL sync."""
import json
from pathlib import Path
from typing import Optional

from app.config import get_settings
from app.db import get_database
from app.db.service import DatabaseService
from app.models import ZoneModel

_ZONES_FILE = Path("zones.json")
_memory_zones: dict[str, list[ZoneModel]] = {}


def _load_zones_from_file() -> None:
    """Load zones from local JSON file."""
    global _memory_zones
    if _ZONES_FILE.exists():
        try:
            with open(_ZONES_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                for cam_id, zlist in data.items():
                    _memory_zones[cam_id] = [ZoneModel(**z) for z in zlist]
        except Exception as e:
            print(f"Warning: Failed to load zones from file: {e}")


def _save_zones_to_file() -> None:
    """Save zones to local JSON file."""
    try:
        data = {
            cam_id: [z.model_dump() for z in zlist]
            for cam_id, zlist in _memory_zones.items()
        }
        with open(_ZONES_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except Exception as e:
        print(f"Warning: Failed to save zones to file: {e}")


# Initialize from file on module load
_load_zones_from_file()


class ZoneStorageService:
    """Service providing resilient zone storage across memory, file, and PostgreSQL."""

    @staticmethod
    async def get_zones(camera_id: str) -> list[ZoneModel]:
        """Get zones for camera, checking PostgreSQL then falling back to memory/file."""
        # Try database first
        try:
            database = get_database()
            async with database.session_factory() as session:
                db_svc = DatabaseService(session)
                db_zones = await db_svc.get_zones_by_camera(camera_id)
                if db_zones:
                    zones = []
                    for z in db_zones:
                        try:
                            poly = json.loads(z.polygon_json)
                        except Exception:
                            poly = []
                        zones.append(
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
                    _memory_zones[camera_id] = zones
                    _save_zones_to_file()
                    return zones
        except Exception as e:
            # PostgreSQL error (e.g. password auth failed or db offline)
            pass

        # Return from memory/file cache
        if camera_id not in _memory_zones:
            _load_zones_from_file()

        return _memory_zones.get(camera_id, [])

    @staticmethod
    async def sync_zones(camera_id: str, zones: list[ZoneModel]) -> list[ZoneModel]:
        """Save and synchronize zones for a camera across memory, file, and PostgreSQL."""
        # 1. Update memory cache and JSON file immediately
        for idx, z in enumerate(zones, start=1):
            if z.id is None:
                z.id = idx

        _memory_zones[camera_id] = zones
        _save_zones_to_file()

        # 2. Try PostgreSQL sync (gracefully handle failure)
        try:
            database = get_database()
            async with database.session_factory() as session:
                db_svc = DatabaseService(session)
                zones_payload = [z.model_dump() for z in zones]
                saved_db_zones = await db_svc.sync_camera_zones(camera_id, zones_payload)
                if saved_db_zones:
                    synced_zones = [
                        ZoneModel(
                            id=z.id,
                            camera_id=z.camera_id,
                            zone_name=z.zone_name,
                            zone_type=z.zone_type.value if hasattr(z.zone_type, "value") else str(z.zone_type),
                            polygon=json.loads(z.polygon_json),
                            frame_width=z.frame_width,
                            frame_height=z.frame_height,
                        )
                        for z in saved_db_zones
                    ]
                    _memory_zones[camera_id] = synced_zones
                    _save_zones_to_file()
                    return synced_zones
        except Exception as e:
            print(f"Note: PostgreSQL zone sync skipped ({e}). Saved to local storage.")

        return _memory_zones[camera_id]

    @staticmethod
    async def add_or_update_zone(camera_id: str, zone: ZoneModel) -> ZoneModel:
        """Add or update a single zone."""
        current = await ZoneStorageService.get_zones(camera_id)
        updated = [z for z in current if z.zone_name != zone.zone_name and z.id != zone.id]
        if zone.id is None:
            zone.id = max([z.id or 0 for z in current] + [0]) + 1
        updated.append(zone)
        await ZoneStorageService.sync_zones(camera_id, updated)
        return zone

    @staticmethod
    async def delete_zone(camera_id: str, zone_id: int) -> bool:
        """Delete a zone by ID."""
        current = await ZoneStorageService.get_zones(camera_id)
        filtered = [z for z in current if z.id != zone_id]
        if len(filtered) == len(current):
            return False
        await ZoneStorageService.sync_zones(camera_id, filtered)
        return True

    @staticmethod
    async def clear_zones(camera_id: str) -> int:
        """Clear all zones for camera."""
        current = await ZoneStorageService.get_zones(camera_id)
        count = len(current)
        await ZoneStorageService.sync_zones(camera_id, [])
        return count
