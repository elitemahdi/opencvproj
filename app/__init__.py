"""Zone Security Backend - Face Detection & Zone Monitoring System.

A FastAPI-based backend for real-time face recognition and security zone monitoring
using YOLO pose detection and face_recognition library.

Architecture:
- config/: Configuration management (Pydantic Settings)
- models/: Pydantic data models & schemas
- services/: Business logic (face recognition, YOLO, zone management)
- routes/: API endpoints (REST + WebSocket)
- deps/: FastAPI dependency injection providers
"""

__version__ = "1.0.0"