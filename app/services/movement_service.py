"""Movement tracking and spatial heatmap generation service with asyncpg connection pooling."""
import asyncio
from datetime import datetime, timezone
from typing import Any, Optional
import asyncpg
import cv2
import numpy as np

from app.config import get_settings


class MovementRecord:
    """In-memory movement record for fallback and fast cache."""
    def __init__(self, camera_id: str, person_name: str, is_authorized: bool, x: int, y: int, timestamp: datetime):
        self.camera_id = camera_id
        self.person_name = person_name
        self.is_authorized = is_authorized
        self.x = x
        self.y = y
        # Store timestamp as naive UTC datetime
        self.timestamp = timestamp if timestamp.tzinfo is None else timestamp.astimezone(timezone.utc).replace(tzinfo=None)


class MovementService:
    """Service for managing spatial tracking and heatmap generation."""

    def __init__(self):
        self.pool: Optional[asyncpg.Pool] = None
        self._memory_records: list[MovementRecord] = []
        self._max_memory_records = 50000

    async def init_pool(self, database_url: str | None = None) -> bool:
        """Initialize PostgreSQL connection pool and verify movements schema."""
        settings = get_settings()
        url = database_url or settings.database_url

        # Convert SQLAlchemy async URL if necessary (postgresql+asyncpg:// -> postgresql://)
        if url.startswith("postgresql+asyncpg://"):
            url = "postgresql://" + url[len("postgresql+asyncpg://"):]
        elif url.startswith("postgresql+psycopg2://"):
            url = "postgresql://" + url[len("postgresql+psycopg2://"):]

        try:
            self.pool = await asyncpg.create_pool(
                dsn=url,
                min_size=2,
                max_size=20,
                timeout=5.0,
                command_timeout=10.0,
            )

            # Create table and index
            async with self.pool.acquire() as conn:
                await conn.execute("""
                    CREATE TABLE IF NOT EXISTS movements (
                        id BIGSERIAL PRIMARY KEY,
                        camera_id VARCHAR(50) NOT NULL,
                        person_name VARCHAR(100) NOT NULL,
                        is_authorized BOOLEAN NOT NULL,
                        x INTEGER NOT NULL,
                        y INTEGER NOT NULL,
                        timestamp TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
                    );

                    CREATE INDEX IF NOT EXISTS idx_movements_filter 
                    ON movements (camera_id, timestamp DESC, is_authorized, person_name);
                """)
            print("PostgreSQL movements table and indexes verified successfully")
            return True
        except Exception as e:
            print(f"Note: PostgreSQL pool initialization skipped ({e}). Using in-memory movement buffer.")
            self.pool = None
            return False

    async def close_pool(self) -> None:
        """Close the PostgreSQL connection pool."""
        if self.pool:
            try:
                await self.pool.close()
                print("PostgreSQL connection pool closed")
            except Exception as e:
                print(f"Error closing PostgreSQL pool: {e}")
            finally:
                self.pool = None

    async def record_movement(
        self,
        camera_id: str,
        person_name: str,
        is_authorized: bool,
        x: int,
        y: int,
    ) -> None:
        """
        Record a movement entry asynchronously.
        Non-blocking insert to PostgreSQL with in-memory buffer fallback.
        """
        now_naive = datetime.now(timezone.utc).replace(tzinfo=None)
        now_aware = datetime.now(timezone.utc)
        clean_name = person_name.strip() if person_name else "Unknown Intruder"

        # 1. Always record in memory cache
        record = MovementRecord(
            camera_id=camera_id,
            person_name=clean_name,
            is_authorized=is_authorized,
            x=int(x),
            y=int(y),
            timestamp=now_naive,
        )
        self._memory_records.append(record)
        if len(self._memory_records) > self._max_memory_records:
            self._memory_records.pop(0)

        # 2. Insert into PostgreSQL if pool is available
        if self.pool:
            try:
                async with self.pool.acquire() as conn:
                    await conn.execute(
                        """
                        INSERT INTO movements (camera_id, person_name, is_authorized, x, y, timestamp)
                        VALUES ($1, $2, $3, $4, $5, $6)
                        """,
                        camera_id,
                        clean_name,
                        is_authorized,
                        int(x),
                        int(y),
                        now_aware,
                    )
            except Exception:
                # Silently catch to keep real-time video stream unaffected
                pass

    def record_movement_background(
        self,
        camera_id: str,
        person_name: str,
        is_authorized: bool,
        x: int,
        y: int,
    ) -> None:
        """Fire-and-forget background task wrapper for WebSocket loop."""
        asyncio.create_task(
            self.record_movement(
                camera_id=camera_id,
                person_name=person_name,
                is_authorized=is_authorized,
                x=x,
                y=y,
            )
        )

    async def generate_heatmap(
        self,
        camera_id: str = "cam_mobile_01",
        person_name: Optional[str] = None,
        only_unauthorized: bool = False,
        start_time_str: Optional[str] = None,
        end_time_str: Optional[str] = None,
        width: int = 640,
        height: int = 480,
    ) -> bytes:
        """
        Generate a 4-channel BGRA PNG heatmap representing spatial movement density.
        Unvisited areas have alpha = 0 (completely transparent).
        """
        try:
            # Parse timestamps with robust offset-naive and offset-aware handling
            start_dt_naive: Optional[datetime] = None
            start_dt_aware: Optional[datetime] = None
            end_dt_naive: Optional[datetime] = None
            end_dt_aware: Optional[datetime] = None

            if start_time_str:
                try:
                    dt = datetime.fromisoformat(start_time_str.replace("Z", "+00:00"))
                    if dt.tzinfo is not None:
                        start_dt_aware = dt.astimezone(timezone.utc)
                        start_dt_naive = start_dt_aware.replace(tzinfo=None)
                    else:
                        start_dt_naive = dt
                        start_dt_aware = dt.replace(tzinfo=timezone.utc)
                except Exception:
                    pass

            if end_time_str:
                try:
                    dt = datetime.fromisoformat(end_time_str.replace("Z", "+00:00"))
                    if dt.tzinfo is not None:
                        end_dt_aware = dt.astimezone(timezone.utc)
                        end_dt_naive = end_dt_aware.replace(tzinfo=None)
                    else:
                        end_dt_naive = dt
                        end_dt_aware = dt.replace(tzinfo=timezone.utc)
                except Exception:
                    pass

            points: list[tuple[int, int]] = []

            # 1. Fetch points from PostgreSQL if pool is active
            if self.pool:
                try:
                    query = """
                        SELECT x, y FROM movements
                        WHERE camera_id = $1
                          AND ($2::text IS NULL OR LOWER(person_name) LIKE LOWER($2))
                          AND ($3::boolean IS FALSE OR is_authorized IS FALSE)
                          AND ($4::timestamptz IS NULL OR timestamp >= $4)
                          AND ($5::timestamptz IS NULL OR timestamp <= $5)
                    """
                    search_name = f"%{person_name.strip()}%" if person_name else None
                    async with self.pool.acquire() as conn:
                        rows = await conn.fetch(
                            query,
                            camera_id,
                            search_name,
                            only_unauthorized,
                            start_dt_aware,
                            end_dt_aware,
                        )
                        for r in rows:
                            points.append((int(r["x"]), int(r["y"])))
                except Exception as e:
                    print(f"Warning querying movements from PostgreSQL: {e}")

            # 2. Fallback to memory records if DB query yielded 0 points or DB is offline
            if not points:
                for rec in self._memory_records:
                    if rec.camera_id != camera_id:
                        continue
                    if only_unauthorized and rec.is_authorized:
                        continue
                    if person_name and person_name.strip().lower() not in rec.person_name.lower():
                        continue
                    if start_dt_naive and rec.timestamp < start_dt_naive:
                        continue
                    if end_dt_naive and rec.timestamp > end_dt_naive:
                        continue
                    points.append((rec.x, rec.y))

            # 3. If no matching tracking coordinates, return a fully transparent 4-channel BGRA PNG
            if not points:
                empty_bgra = np.zeros((height, width, 4), dtype=np.uint8)
                _, png_bytes = cv2.imencode(".png", empty_bgra)
                return png_bytes.tobytes()

            # 4. Build 2D float32 density matrix
            density = np.zeros((height, width), dtype=np.float32)
            for px, py in points:
                # Clamp to image dimensions
                cx = max(0, min(width - 1, px))
                cy = max(0, min(height - 1, py))
                density[cy, cx] += 1.0

            # 5. Apply Gaussian blur to smooth discrete points into smooth heat contours
            ksize = (45, 45) if width >= 600 else (31, 31)
            sigma = 0
            blurred = cv2.GaussianBlur(density, ksize, sigma)

            # 6. Normalize density matrix to [0, 255] (uint8)
            max_density = np.max(blurred)
            if max_density > 0:
                norm = (blurred / max_density * 255.0).astype(np.uint8)
            else:
                norm = np.zeros((height, width), dtype=np.uint8)

            # 7. Apply COLORMAP_JET
            colormap_bgr = cv2.applyColorMap(norm, cv2.COLORMAP_JET)

            # 8. Generate alpha channel (transparent where density is below threshold)
            threshold = 6
            alpha = np.where(
                norm > threshold,
                np.clip((norm.astype(np.float32) / 255.0) * 190.0 + 40.0, 0, 210).astype(np.uint8),
                0
            ).astype(np.uint8)

            # 9. Merge into 4-channel BGRA
            bgra = cv2.merge([
                colormap_bgr[:, :, 0],
                colormap_bgr[:, :, 1],
                colormap_bgr[:, :, 2],
                alpha,
            ])

            # 10. Return encoded PNG
            _, png_bytes = cv2.imencode(".png", bgra)
            return png_bytes.tobytes()
        except Exception as err:
            print(f"Error generating heatmap: {err}")
            empty_bgra = np.zeros((height, width, 4), dtype=np.uint8)
            _, png_bytes = cv2.imencode(".png", empty_bgra)
            return png_bytes.tobytes()


# Global movement service singleton
_movement_service: MovementService | None = None


def get_movement_service() -> MovementService:
    """Get or create the MovementService singleton."""
    global _movement_service
    if _movement_service is None:
        _movement_service = MovementService()
    return _movement_service
