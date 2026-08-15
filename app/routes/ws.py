"""WebSocket routes for real-time camera streaming and face detection."""
import base64
import json
from typing import Any

import cv2
import numpy as np
from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect

from app.deps import FaceServiceDep, YoloServiceDep, FaceDetectionServiceDep
from app.models import StreamResponse
from app.services import FaceRecognitionService, YOLOPoseService, FaceDetectionService

router = APIRouter(tags=["stream"])


@router.websocket("/ws/stream/{camera_id}")
async def camera_stream_websocket(
    websocket: WebSocket,
    camera_id: str,
    face_service: FaceRecognitionService = FaceServiceDep,
    yolo_service: YOLOPoseService = YoloServiceDep,
    face_detection_service: FaceDetectionService = FaceDetectionServiceDep,
):
    """
    WebSocket endpoint for real-time camera streaming with face detection.

    Message formats:
    - Client -> Server: {"frame": "base64_encoded_image"}
    - Server -> Client: StreamResponse (see models.py)
    """
    await websocket.accept()

    # Load known face encodings
    known_encodings, known_names = face_service.get_known_encodings()

    try:
        while True:
            data_text = await websocket.receive_text()
            data = json.loads(data_text)

            # Handle frame processing
            if "frame" in data:
                await _process_frame(
                    websocket=websocket,
                    camera_id=camera_id,
                    frame_data=data["frame"],
                    face_service=face_service,
                    yolo_service=yolo_service,
                    face_detection_service=face_detection_service,
                    known_encodings=known_encodings,
                    known_names=known_names,
                )

    except WebSocketDisconnect:
        print(f"Camera stream disconnected: {camera_id}")
    except Exception as e:
        print(f"WebSocket error for {camera_id}: {e}")
        await websocket.close(code=1011, reason=str(e))


async def _process_frame(
    websocket: WebSocket,
    camera_id: str,
    frame_data: str,
    face_service: FaceRecognitionService,
    yolo_service: YOLOPoseService,
    face_detection_service: FaceDetectionService,
    known_encodings: list[list[float]],
    known_names: list[str],
) -> None:
    """Process a single frame and send detection results."""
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

        # Process each detection for face recognition
        authorized_status: dict[int, tuple[bool, str]] = {}

        for i, detection in enumerate(detections):
            left, top, right, bottom = detection.box

            # Crop face region
            crop = frame[top:bottom, left:right]
            if crop.size == 0:
                authorized_status[i] = (False, "Unknown Intruder")
                continue

            # Get face encoding
            rgb_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            crop_encodings = face_service.encode_face(rgb_crop)

            if len(crop_encodings) > 0 and len(known_encodings) > 0:
                is_authorized, name, _ = face_service.identify_face(crop_encodings[0])
                authorized_status[i] = (is_authorized, name)
            else:
                authorized_status[i] = (False, "Unknown Intruder")

        # Check face authorization
        updated_detections, alert_messages = face_detection_service.check_authorization(
            detections, authorized_status
        )

        # Build response
        response_detections = []
        for det in updated_detections:
            response_detections.append(
                {
                    "box": list(det.box),
                    "frame_size": [w, h],
                    "is_authorized": det.is_authorized,
                    "is_alert": det.is_alert if hasattr(det, 'is_alert') else False,
                    "status": getattr(det, "status", "Unknown"),
                    "name": det.name,
                }
            )

        response = StreamResponse(
            camera_id=camera_id,
            alert=len(alert_messages) > 0,
            message=" | ".join(alert_messages) if alert_messages else "Monitoring Active",
            detections=response_detections,
            unauthorized_zone=[],
            restricted_zone=[],
        )

        await websocket.send_json(response.model_dump())

    except Exception as e:
        print(f"Frame processing error: {e}")
        # Send error response
        await websocket.send_json(
            {
                "camera_id": camera_id,
                "alert": True,
                "message": f"Processing error: {str(e)}",
                "detections": [],
                "unauthorized_zone": [],
                "restricted_zone": [],
            }
        )


@router.websocket("/ws/zones/{camera_id}")
async def zones_websocket(
    websocket: WebSocket,
    camera_id: str,
):
    """Legacy zone endpoint - returns empty zones for compatibility."""
    await websocket.accept()
    await websocket.send_json(
        {
            "unauthorized_zone": [],
            "restricted_zone": [],
        }
    )
    try:
        while True:
            await websocket.receive_json()
            await websocket.send_json(
                {
                    "unauthorized_zone": [],
                    "restricted_zone": [],
                }
            )
    except WebSocketDisconnect:
        pass