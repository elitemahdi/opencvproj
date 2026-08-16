"""WebSocket routes for real-time camera streaming, zone monitoring, and face detection."""
import base64
import json
from typing import Any, Optional

import cv2
import numpy as np
from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect

from app.db import get_database
from app.db.service import DatabaseService
from app.deps import FaceDetectionServiceDep, FaceServiceDep, YoloServiceDep
from app.models import Detection, StreamResponse, ZoneModel
from app.services import FaceDetectionService, FaceRecognitionService, YOLOPoseService

router = APIRouter(tags=["stream"])

# In-memory runtime camera zones cache: camera_id -> list[ZoneModel]
_camera_zones: dict[str, list[ZoneModel]] = {}


async def _get_or_load_camera_zones(camera_id: str) -> list[ZoneModel]:
    """Get active zones for a camera, loading from DB if not yet cached."""
    if camera_id in _camera_zones:
        return _camera_zones[camera_id]

    zones: list[ZoneModel] = []
    try:
        database = get_database()
        async with database.session_factory() as session:
            db_service = DatabaseService(session)
            db_zones = await db_service.get_zones_by_camera(camera_id)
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
    except Exception as e:
        print(f"Warning loading zones from DB for {camera_id}: {e}")

    _camera_zones[camera_id] = zones
    return zones


@router.websocket("/ws/stream/{camera_id}")
async def camera_stream_websocket(
    websocket: WebSocket,
    camera_id: str,
    face_service: FaceRecognitionService = FaceServiceDep,
    yolo_service: YOLOPoseService = YoloServiceDep,
    face_detection_service: FaceDetectionService = FaceDetectionServiceDep,
):
    """
    WebSocket endpoint for real-time camera streaming with role-based zone security.

    Message formats:
    - Frame: {"frame": "base64_encoded_image"}
    - Zone Sync: {"zones_update": [{"zone_name": "...", "zone_type": "banned", "polygon": [...]}]}
    - Single Zone Update: {"zone_update": [...], "zone_type": "banned", "zone_name": "..."}
    """
    await websocket.accept()

    # Load known face encodings and roles
    known_encodings, known_names, known_roles = face_service.get_known_encodings()

    # Ensure zones are loaded
    current_zones = await _get_or_load_camera_zones(camera_id)

    # Send initial zones configuration to client
    await websocket.send_json(
        {
            "status": "connected",
            "camera_id": camera_id,
            "zones": [z.model_dump() for z in current_zones],
        }
    )

    try:
        while True:
            data_text = await websocket.receive_text()
            data = json.loads(data_text)

            # 1. Handle Bulk Zones Sync
            if "zones_update" in data:
                raw_zones = data.get("zones_update", [])
                new_zones: list[ZoneModel] = []
                for rz in raw_zones:
                    new_zones.append(
                        ZoneModel(
                            camera_id=camera_id,
                            zone_name=rz.get("zone_name", "Security Zone"),
                            zone_type=rz.get("zone_type", "banned"),
                            polygon=rz.get("polygon", []),
                        )
                    )
                _camera_zones[camera_id] = new_zones
                # Persist to database in background
                try:
                    database = get_database()
                    async with database.session_factory() as session:
                        db_service = DatabaseService(session)
                        await db_service.sync_camera_zones(
                            camera_id=camera_id,
                            zones_data=[z.model_dump() for z in new_zones],
                        )
                except Exception as e:
                    print(f"Warning saving zones to DB: {e}")

                await websocket.send_json(
                    {
                        "status": "zones_synced",
                        "camera_id": camera_id,
                        "zones": [z.model_dump() for z in new_zones],
                    }
                )
                continue

            # 2. Handle Single Zone Update (Legacy or single add)
            if "zone_update" in data:
                zone_type = data.get("zone_type", "banned")
                zone_name = data.get("zone_name", f"{zone_type.capitalize()} Area")
                polygon = data.get("zone_update", [])
                if polygon and len(polygon) >= 3:
                    zone_obj = ZoneModel(
                        camera_id=camera_id,
                        zone_name=zone_name,
                        zone_type=zone_type,
                        polygon=polygon,
                    )
                    # Replace or add
                    existing = _camera_zones.get(camera_id, [])
                    existing = [z for z in existing if z.zone_name != zone_name]
                    existing.append(zone_obj)
                    _camera_zones[camera_id] = existing

                await websocket.send_json(
                    {
                        "status": "zones_updated",
                        "camera_id": camera_id,
                        "zones": [z.model_dump() for z in _camera_zones.get(camera_id, [])],
                    }
                )
                continue

            # 3. Handle Video Frame
            if "frame" in data:
                active_zones = _camera_zones.get(camera_id, [])
                await _process_frame(
                    websocket=websocket,
                    camera_id=camera_id,
                    frame_data=data["frame"],
                    face_service=face_service,
                    yolo_service=yolo_service,
                    face_detection_service=face_detection_service,
                    zones=active_zones,
                )

    except WebSocketDisconnect:
        print(f"Camera stream disconnected: {camera_id}")
    except Exception as e:
        print(f"WebSocket error for {camera_id}: {e}")
        try:
            await websocket.close(code=1011, reason=str(e))
        except Exception:
            pass


async def _process_frame(
    websocket: WebSocket,
    camera_id: str,
    frame_data: str,
    face_service: FaceRecognitionService,
    yolo_service: YOLOPoseService,
    face_detection_service: FaceDetectionService,
    zones: list[ZoneModel],
) -> None:
    """Process a single frame with person detection, face recognition, and multi-zone rules."""
    try:
        # Decode base64 frame
        img_bytes = base64.b64decode(frame_data)
        np_arr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if frame is None:
            return

        h, w, _ = frame.shape

        # Run YOLO pose detection
        results = yolo_service.predict(frame)
        detections = yolo_service.extract_detections(frame, results)

        # Process each detection for face recognition & role lookup
        person_identities: dict[int, tuple[bool, str, str]] = {}

        for i, detection in enumerate(detections):
            left, top, right, bottom = detection.box

            # Crop face region
            crop = frame[top:bottom, left:right]
            if crop.size == 0:
                person_identities[i] = (False, "Unknown Intruder", "unknown")
                continue

            # Get face encoding
            rgb_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            crop_encodings = face_service.encode_face(rgb_crop)

            if len(crop_encodings) > 0:
                is_authorized, name, role, _ = face_service.identify_face(crop_encodings[0])
                person_identities[i] = (is_authorized, name, role)
            else:
                person_identities[i] = (False, "Unknown Intruder", "unknown")

        # Evaluate Detections against Security Zones (Banned, Secured, Admin)
        updated_detections, alert_messages, overall_alert = face_detection_service.evaluate_detections_and_zones(
            detections=detections,
            person_identities=person_identities,
            zones=zones,
            frame_width=w,
            frame_height=h,
        )

        # Build response
        response_detections: list[Detection] = []
        for det in updated_detections:
            response_detections.append(
                Detection(
                    box=list(det.box),
                    frame_size=[w, h],
                    is_authorized=det.is_authorized,
                    is_alert=det.is_alert,
                    status=det.status,
                    name=det.name,
                    role=det.role,
                    in_zones=det.in_zones,
                )
            )

        # Overall status message
        if alert_messages:
            summary_msg = " | ".join(alert_messages)
        elif len(response_detections) > 0:
            summary_msg = f"Monitoring: {len(response_detections)} person(s) active - Zones Normal"
        else:
            summary_msg = "Monitoring Active - All Zones Clear"

        response = StreamResponse(
            camera_id=camera_id,
            alert=overall_alert,
            message=summary_msg,
            detections=response_detections,
            zones=zones,
        )

        await websocket.send_json(response.model_dump())

    except Exception as e:
        print(f"Frame processing error: {e}")
        await websocket.send_json(
            {
                "camera_id": camera_id,
                "alert": True,
                "message": f"Processing error: {str(e)}",
                "detections": [],
                "zones": [z.model_dump() for z in zones],
            }
        )


@router.websocket("/ws/zones/{camera_id}")
async def zones_websocket(
    websocket: WebSocket,
    camera_id: str,
):
    """Zones websocket for real-time zone queries and subscriptions."""
    await websocket.accept()
    zones = await _get_or_load_camera_zones(camera_id)
    await websocket.send_json({"camera_id": camera_id, "zones": [z.model_dump() for z in zones]})
    try:
        while True:
            data = await websocket.receive_json()
            if "zones_update" in data:
                raw_zones = data.get("zones_update", [])
                new_zones = [
                    ZoneModel(
                        camera_id=camera_id,
                        zone_name=rz.get("zone_name", "Zone"),
                        zone_type=rz.get("zone_type", "banned"),
                        polygon=rz.get("polygon", []),
                    )
                    for rz in raw_zones
                ]
                _camera_zones[camera_id] = new_zones
            await websocket.send_json(
                {
                    "camera_id": camera_id,
                    "zones": [z.model_dump() for z in _camera_zones.get(camera_id, [])],
                }
            )
    except WebSocketDisconnect:
        pass