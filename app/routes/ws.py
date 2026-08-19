"""WebSocket routes for high-speed, GPU-accelerated camera streaming, zone monitoring, and face detection."""
import asyncio
import base64
import json
import math
import time
from typing import Any, Optional

import cv2
import numpy as np
from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect

from app.deps import FaceDetectionServiceDep, FaceServiceDep, HeatmapServiceDep, YoloServiceDep
from app.models import Detection, HeatmapBackgroundRequest, HeatmapBackgroundResponse, HeatmapControlRequest, HeatmapData, StreamResponse, ZoneModel
from app.services import FaceDetectionService, FaceRecognitionService, HeatmapService, YOLOPoseService
from app.services.zone_storage import ZoneStorageService

router = APIRouter(tags=["stream"])


class StreamFaceTracker:
    """Fast spatial face tracker that caches identities across frames to prevent CPU lag."""

    def __init__(self, max_distance: float = 90.0, refresh_interval: int = 20):
        self.max_distance = max_distance
        self.refresh_interval = refresh_interval
        # track_id -> [cx, cy, is_authorized, name, role, frame_age]
        self._tracks: dict[int, list[Any]] = {}
        self._next_id = 0

    def get_and_update_identities(
        self,
        frame: np.ndarray,
        detections: list[Any],
        face_service: FaceRecognitionService,
    ) -> dict[int, tuple[bool, str, str]]:
        """Identify faces, reusing cached identities for smoothly tracked faces."""
        identities: dict[int, tuple[bool, str, str]] = {}
        used_track_ids = set()

        for i, det in enumerate(detections):
            cx, cy = det.center_point
            matched_tid = None
            min_dist = float("inf")

            # Match with existing track
            for tid, tinfo in self._tracks.items():
                if tid in used_track_ids:
                    continue
                tx, ty = tinfo[0], tinfo[1]
                dist = math.hypot(cx - tx, cy - ty)
                if dist < self.max_distance and dist < min_dist:
                    min_dist = dist
                    matched_tid = tid

            # Check if we can reuse cached identity
            if matched_tid is not None:
                used_track_ids.add(matched_tid)
                tinfo = self._tracks[matched_tid]
                tinfo[0] = cx
                tinfo[1] = cy
                tinfo[5] += 1  # Increment frame age

                # If identity is fresh, reuse it immediately (0ms latency)
                if tinfo[5] < self.refresh_interval:
                    identities[i] = (tinfo[2], tinfo[3], tinfo[4])
                    continue

            # Need to run face recognition (new face or refreshed cache)
            left, top, right, bottom = det.box
            crop = frame[top:bottom, left:right]

            is_auth, name, role = False, "Unknown Intruder", "unknown"
            if crop.size > 0:
                rgb_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                # Resize to small size for 10x faster face encoding
                ch, cw, _ = rgb_crop.shape
                if ch > 160 or cw > 160:
                    rgb_crop = cv2.resize(rgb_crop, (150, 150), interpolation=cv2.INTER_LINEAR)
                encs = face_service.encode_face(rgb_crop)
                if len(encs) > 0:
                    is_auth, name, role, _ = face_service.identify_face(encs[0])

            identities[i] = (is_auth, name, role)

            # Store in track
            if matched_tid is not None:
                self._tracks[matched_tid] = [cx, cy, is_auth, name, role, 0]
            else:
                self._tracks[self._next_id] = [cx, cy, is_auth, name, role, 0]
                used_track_ids.add(self._next_id)
                self._next_id += 1

        # Prune dead tracks that weren't seen
        dead_ids = [tid for tid in self._tracks if tid not in used_track_ids]
        for tid in dead_ids:
            self._tracks[tid][5] += 1
            if self._tracks[tid][5] > 30:  # Delete after 30 dropped frames
                del self._tracks[tid]

        return identities


@router.websocket("/ws/stream/{camera_id}")
async def camera_stream_websocket(
    websocket: WebSocket,
    camera_id: str,
    face_service: FaceRecognitionService = FaceServiceDep,
    yolo_service: YOLOPoseService = YoloServiceDep,
    face_detection_service: FaceDetectionService = FaceDetectionServiceDep,
):
    """
    High-performance WebSocket endpoint for real-time camera streaming with role-based zone security.
    """
    await websocket.accept()

    try:
        # Initialize heatmap service
        heatmap_service = get_heatmap_service(camera_id)
        active_zones = await ZoneStorageService.get_zones(camera_id)
        tracker = StreamFaceTracker()

        # Send initial zones configuration to client
        await websocket.send_json(
            {
                "status": "connected",
                "camera_id": camera_id,
                "zones": [z.model_dump() for z in active_zones],
            }
        )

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
                active_zones = await ZoneStorageService.sync_zones(camera_id, new_zones)

                await websocket.send_json(
                    {
                        "status": "zones_synced",
                        "camera_id": camera_id,
                        "zones": [z.model_dump() for z in active_zones],
                    }
                )
                continue

            # 2. Handle Single Zone Update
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
                    await ZoneStorageService.add_or_update_zone(camera_id, zone_obj)
                    active_zones = await ZoneStorageService.get_zones(camera_id)

                await websocket.send_json(
                    {
                        "status": "zones_updated",
                        "camera_id": camera_id,
                        "zones": [z.model_dump() for z in active_zones],
                    }
                )
                continue

            # 3. Handle Heatmap Background Image
            if "heatmap_background" in data:
                frame_data = data["heatmap_background"]
                img_bytes = base64.b64decode(frame_data)
                np_arr = np.frombuffer(img_bytes, np.uint8)
                frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
                if frame is not None:
                    if not heatmap_service._initialized:
                        heatmap_service.initialize(frame)
                    else:
                        heatmap_service.set_background_image(frame)
                    response = HeatmapBackgroundResponse(
                        status="success",
                        message="Heatmap background updated",
                        camera_id=camera_id,
                        frame_width=frame.shape[1],
                        frame_height=frame.shape[0],
                    )
                    await websocket.send_json(response.model_dump())
                continue

            # 4. Handle Heatmap Control
            if "heatmap_control" in data:
                action = data.get("heatmap_control")
                if action == "enable":
                    heatmap_service.toggle_enabled(True)
                elif action == "disable":
                    heatmap_service.toggle_enabled(False)
                elif action == "reset":
                    heatmap_service.reset_heatmap()
                response = HeatmapBackgroundResponse(
                    status="success",
                    message=f"Heatmap {action}d",
                    camera_id=camera_id,
                    frame_width=heatmap_service._frame_width,
                    frame_height=heatmap_service._frame_height,
                )
                await websocket.send_json(response.model_dump())
                continue

            # 5. Handle Heatmap Data Request
            if data.get("get_heatmap") is True:
                heatmap_data = heatmap_service.get_heatmap_data()
                await websocket.send_json(heatmap_data.model_dump())
                continue

            # 6. Handle Video Frame (Ultra-fast in-memory processing)
            if "frame" in data:
                await _process_frame(
                    websocket=websocket,
                    camera_id=camera_id,
                    frame_data=data["frame"],
                    face_service=face_service,
                    yolo_service=yolo_service,
                    face_detection_service=face_detection_service,
                    heatmap_service=heatmap_service,
                    zones=active_zones,
                    tracker=tracker,
                )

    except WebSocketDisconnect:
        pass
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
    heatmap_service: HeatmapService,
    zones: list[ZoneModel],
    tracker: StreamFaceTracker,
) -> None:
    """Process a single frame with GPU pose detection, cached face recognition, and multi-zone rules."""
    try:
        # 1. Decode base64 frame
        img_bytes = base64.b64decode(frame_data)
        np_arr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if frame is None:
            return

        h, w, _ = frame.shape

        # Initialize heatmap if not already done
        if not heatmap_service._initialized:
            heatmap_service.initialize(frame)

        # 2. GPU Accelerated YOLO pose detection (1-3ms)
        results = yolo_service.predict(frame)
        detections = yolo_service.extract_detections(frame, results)

        # 3. Update heatmap with person detections
        detection_boxes = [det.box for det in detections]
        heatmap_service.update_heatmap(detection_boxes)

        # 4. Fast face tracker with cached identity (0.01ms)
        person_identities = tracker.get_and_update_identities(
            frame=frame,
            detections=detections,
            face_service=face_service,
        )

        # 5. Instant multi-zone breach evaluation (0.05ms)
        updated_detections, alert_messages, overall_alert = face_detection_service.evaluate_detections_and_zones(
            detections=detections,
            person_identities=person_identities,
            zones=zones,
            frame_width=w,
            frame_height=h,
        )

        # 6. Build response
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

        # 7. Get heatmap data
        heatmap_data = heatmap_service.get_heatmap_data()

        # 8. Overall status message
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
            heatmap=heatmap_data,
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
    zones = await ZoneStorageService.get_zones(camera_id)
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
                zones = await ZoneStorageService.sync_zones(camera_id, new_zones)
            await websocket.send_json(
                {
                    "camera_id": camera_id,
                    "zones": [z.model_dump() for z in zones],
                }
            )
    except WebSocketDisconnect:
        pass