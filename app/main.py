"""Main application factory with lifespan management."""
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.db import get_database
from app.db.models import Base
from app.routes import rest, ws
from app.services import get_face_service, get_yolo_service, get_face_detection_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan manager.

    Handles startup (model loading, warmup) and shutdown (cleanup).
    """
    # Startup
    settings = get_settings()
    print(f"--- Starting {settings.app_name} v{settings.app_version} ---")
    print(f"Device: {settings.get_device()}")
    print(f"Faces directory: {settings.faces_dir}")
    print(f"YOLO model: {settings.yolo_model_path}")
    print(f"Database: {settings.database_url}")

    # Initialize database
    database = get_database()
    try:
        async with database.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        print("Database tables created/verified")
    except Exception as e:
        print(f"Warning: Database initialization failed: {e}")

    # Pre-warm services (triggers lazy loading)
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
        description="Face Detection Backend with Face Recognition and Pose Detection",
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

    return app


# Create the app instance
app = create_app()