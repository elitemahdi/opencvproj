"""Main application factory with lifespan management."""
from contextlib import asynccontextmanager
from typing import Optional
from fastapi import FastAPI, Query, Response
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.db import get_database
from app.db.models import Base
from app.routes import rest, ws
from app.services import (
    get_face_service,
    get_yolo_service,
    get_face_detection_service,
    get_movement_service,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan manager.

    Handles startup (model loading, warmup, db pools) and shutdown (cleanup).
    """
    # Startup
    settings = get_settings()
    print(f"--- Starting {settings.app_name} v{settings.app_version} ---")
    print(f"Device: {settings.get_device()}")
    print(f"YOLO model: {settings.yolo_model_path}")
    print(f"Database: {settings.database_url}")

    # Ensure target database exists in PostgreSQL
    from app.db import ensure_database_exists
    await ensure_database_exists(settings.database_url)

    # Initialize database tables via SQLAlchemy
    database = get_database()
    try:
        async with database.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        print("Database tables created/verified")
    except Exception as e:
        print(f"Warning: Database initialization failed: {e}")

    # Initialize asyncpg connection pool for movements
    movement_service = get_movement_service()
    await movement_service.init_pool(settings.database_url)

    # Pre-warm services (triggers lazy loading & CUDA warmup)
    face_service = get_face_service()
    get_yolo_service()
    get_face_detection_service()

    # Sync face encodings from DB if available
    try:
        from app.db.service import DatabaseService
        async with database.session_factory() as session:
            db_svc = DatabaseService(session)
            db_faces = await db_svc.get_all_registered_faces()
            if db_faces:
                face_service.sync_with_db_faces(db_faces)
                print(f"Synced {len(db_faces)} registered faces from database")
    except Exception as e:
        print(f"Note: Face database sync skipped: {e}")

    print("All services initialized successfully")

    yield

    # Shutdown
    print(f"--- Shutting down {settings.app_name} ---")
    await movement_service.close_pool()
    await database.close()


def create_app() -> FastAPI:
    """
    Create and configure the FastAPI application.

    This factory pattern allows for easy testing and multiple app instances.
    """
    settings = get_settings()

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="Face Detection Backend with Face Recognition, Pose Detection, and Spatial Movement Heatmaps",
        lifespan=lifespan,
        debug=settings.debug,
    )

    # CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Include routers
    app.include_router(rest.router)
    app.include_router(ws.router)

    # Root endpoint
    @app.get("/")
    async def root():
        return {
            "status": "Security Backend Running",
            "version": settings.app_version,
            "docs": "/docs",
        }

    # Direct root-level Heatmap generation endpoint
    @app.get("/generate-heatmap")
    async def generate_heatmap(
        camera_id: str = Query("cam_mobile_01", description="Camera identifier"),
        person_name: Optional[str] = Query(None, description="Filter by person name"),
        only_unauthorized: bool = Query(False, description="Filter only unauthorized intruders"),
        start_time: Optional[str] = Query(None, description="ISO-8601 start timestamp"),
        end_time: Optional[str] = Query(None, description="ISO-8601 end timestamp"),
        width: int = Query(640, ge=100, le=3840, description="Output image width"),
        height: int = Query(480, ge=100, le=2160, description="Output image height"),
    ):
        """Generate a 4-channel BGRA PNG spatial density heatmap."""
        movement_service = get_movement_service()
        png_bytes = await movement_service.generate_heatmap(
            camera_id=camera_id,
            person_name=person_name,
            only_unauthorized=only_unauthorized,
            start_time_str=start_time,
            end_time_str=end_time,
            width=width,
            height=height,
        )
        return Response(content=png_bytes, media_type="image/png")

    return app


# Create the app instance
app = create_app()