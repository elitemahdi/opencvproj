# Zone Security Backend

A FastAPI-based backend for real-time face recognition and security zone monitoring using YOLO pose detection.

## Architecture

```
app/
├── config/         # Configuration management (Pydantic Settings)
├── models/         # Pydantic data models & schemas
├── services/       # Business logic (face recognition, YOLO, zone management)
├── routes/         # API endpoints (REST + WebSocket)
├── deps/           # FastAPI dependency injection providers
��── main.py         # Application factory with lifespan
```

## Quick Start

```bash
# Install dependencies
pip install -e ".[dev]"

# Run the server
python run.py
```

## Configuration

Copy `.env.example` to `.env` and adjust settings:

```bash
cp .env.example .env
```

## API Endpoints

### REST
- `GET /api/health` - Health check
- `POST /api/register-person` - Register a new authorized face (multipart/form-data)

### WebSocket
- `WS /ws/stream/{camera_id}` - Real-time video stream with detection
- `WS /ws/zones/{camera_id}` - Zone management only

## Development

```bash
# Run tests
pytest

# Lint
ruff check .

# Format
ruff format .

# Type check
mypy app
```