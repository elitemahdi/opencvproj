"""Application settings using Pydantic Settings for environment-based config."""
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # App
    app_name: str = "Zone Security Backend"
    app_version: str = "1.0.0"
    debug: bool = Field(default=False, alias="DEBUG")

    # Server
    host: str = Field(default="0.0.0.0", alias="HOST")
    port: int = Field(default=8000, alias="PORT")
    reload: bool = Field(default=False, alias="RELOAD")

    # Paths
    faces_dir: Path = Field(default=Path("authorized_faces"), alias="FACES_DIR")
    models_dir: Path = Field(default=Path("."), alias="MODELS_DIR")

    # Models
    yolo_model_name: str = Field(default="yolov8n-pose.pt", alias="YOLO_MODEL")
    yolo_device: str = Field(default="auto", alias="YOLO_DEVICE")  # auto, cuda, cpu

    # Face recognition
    face_tolerance: float = Field(default=0.55, alias="FACE_TOLERANCE")
    face_model: str = Field(default="hog", alias="FACE_MODEL")  # hog, cnn

    # Zone defaults
    default_unauth_zone: list[list[int]] = Field(default_factory=list, alias="DEFAULT_UNAUTH_ZONE")
    default_restr_zone: list[list[int]] = Field(default_factory=list, alias="DEFAULT_RESTR_ZONE")

    # CORS
    cors_origins: list[str] = Field(default_factory=lambda: ["*"], alias="CORS_ORIGINS")

    # WebSocket
    ws_max_message_size: int = Field(default=16 * 1024 * 1024, alias="WS_MAX_MESSAGE_SIZE")  # 16MB

    # Database
    database_url: str = Field(
        default="postgresql+asyncpg://postgres:postgres@localhost:5432/zone_security",
        alias="DATABASE_URL",
    )

    @property
    def yolo_model_path(self) -> Path:
        """Full path to YOLO model file."""
        return self.models_dir / self.yolo_model_name

    def get_device(self) -> str:
        """Resolve device string - auto-detect CUDA if available."""
        if self.yolo_device == "auto":
            try:
                import torch
                return "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                return "cpu"
        return self.yolo_device


@lru_cache
def get_settings() -> Settings:
    """Cached settings instance - use as FastAPI dependency."""
    return Settings()