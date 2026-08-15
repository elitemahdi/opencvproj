# import base64
# import json
# import os
# import cv2
# import face_recognition
# from fastapi import (
#     FastAPI,
#     File,
#     Form,
#     HTTPException,
#     UploadFile,
#     WebSocket,
#     WebSocketDisconnect,
# )
# from fastapi.middleware.cors import CORSMiddleware
# import numpy as np
# import torch
# from ultralytics import YOLO
#
# app = FastAPI(title="Zone Security Backend")
#
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )
#
# FACES_DIR = "authorized_faces"
# os.makedirs(FACES_DIR, exist_ok=True)
#
# # 1. CUDA GPU Model Setup
# device = "cuda" if torch.cuda.is_available() else "cpu"
# yolo_model = YOLO("yolov8n-pose.pt").to(device)
#
# if device == "cuda":
#     dummy_img = np.zeros((320, 320, 3), dtype=np.uint8)
#     yolo_model(dummy_img, verbose=False, device=device)
#
# print(f"--- Running Dual-Zone Security on device: {device.upper()} ---")
#
# # Multi-Zone Storage: { camera_id: {"unauthorized_zone": [...], "restricted_zone": [...]} }
# camera_states = {}
#
#
# def load_whitelist_encodings():
#     encodings, names = [], []
#     for filename in os.listdir(FACES_DIR):
#         if filename.lower().endswith((".jpg", ".jpeg", ".png")):
#             filepath = os.path.join(FACES_DIR, filename)
#             image = face_recognition.load_image_file(filepath)
#             face_encs = face_recognition.face_encodings(image)
#             if len(face_encs) > 0:
#                 encodings.append(face_encs[0])
#                 names.append(
#                     os.path.splitext(filename)[0].replace("_", " ").title()
#                 )
#     return encodings, names
#
#
# def is_inside_zone(point: tuple[int, int], polygon: list) -> bool:
#     if not polygon or len(polygon) < 3:
#         return False
#     poly_np = np.array(polygon, np.int32)
#     return (
#         cv2.pointPolygonTest(poly_np, (float(point[0]), float(point[1])), False)
#         >= 0
#     )
#
#
# @app.get("/")
# def read_root():
#     return {"status": "Security Backend Running"}
#
#
# @app.post("/register-person")
# async def register_person(name: str = Form(...), file: UploadFile = File(...)):
#     clean_name = name.strip().lower().replace(" ", "_")
#     if not clean_name:
#         raise HTTPException(
#             status_code=400, detail="Name field cannot be empty."
#         )
#
#     contents = await file.read()
#     nparr = np.frombuffer(contents, np.uint8)
#     frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
#
#     if frame is None:
#         raise HTTPException(
#             status_code=400, detail="Invalid image file uploaded."
#         )
#
#     rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#     face_locations = face_recognition.face_locations(rgb_frame)
#
#     if len(face_locations) == 0:
#         raise HTTPException(
#             status_code=400, detail="No face detected. Please try again."
#         )
#
#     image_filename = f"{clean_name}.jpg"
#     filepath = os.path.join(FACES_DIR, image_filename)
#     cv2.imwrite(filepath, frame)
#
#     return {"status": "success", "message": f"Registered {name}!"}
#
#
# @app.websocket("/ws/stream/{camera_id}")
# async def camera_stream_websocket(websocket: WebSocket, camera_id: str):
#     await websocket.accept()
#
#     if camera_id not in camera_states:
#         camera_states[camera_id] = {
#             "unauthorized_zone": [],  # Banned for Unknowns
#             "restricted_zone": [],  # Strictly No Entry for ANYONE
#         }
#
#     known_encodings, known_names = load_whitelist_encodings()
#
#     try:
#         while True:
#             data_text = await websocket.receive_text()
#             data = json.loads(data_text)
#
#             # Update Multi-Zone Polygons from Flutter UI
#             if "zone_update" in data:
#                 zone_type = data.get("zone_type", "unauthorized_zone")
#                 camera_states[camera_id][zone_type] = data["zone_update"]
#                 await websocket.send_json({"status": "zones_updated"})
#                 continue
#
#             if "frame" in data:
#                 img_bytes = base64.b64decode(data["frame"])
#                 np_arr = np.frombuffer(img_bytes, np.uint8)
#                 frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
#
#                 if frame is None:
#                     continue
#
#                 h, w, _ = frame.shape
#                 unauth_zone = camera_states[camera_id]["unauthorized_zone"]
#                 restr_zone = camera_states[camera_id]["restricted_zone"]
#
#                 detections = []
#                 alert_status = False
#                 alert_messages = []
#
#                 results = yolo_model.predict(frame, device=device, verbose=False)
#
#                 if (
#                     len(results) > 0
#                     and results[0].keypoints is not None
#                     and results[0].boxes is not None
#                 ):
#                     keypoints_data = results[0].keypoints.data.cpu().numpy()
#                     boxes_data = results[0].boxes.xyxy.cpu().numpy()
#
#                     for keypoints, person_box in zip(keypoints_data, boxes_data):
#                         face_pts = keypoints[:5]
#                         valid_pts = [pt[:2] for pt in face_pts if pt[2] > 0.3]
#
#                         if len(valid_pts) > 0:
#                             pts_array = np.array(valid_pts)
#                             min_x, min_y = np.min(pts_array, axis=0)
#                             max_x, max_y = np.max(pts_array, axis=0)
#
#                             pad_w = int((max_x - min_x) * 0.6) + 15
#                             pad_h = int((max_y - min_y) * 0.6) + 15
#
#                             left = max(0, int(min_x - pad_w))
#                             top = max(0, int(min_y - pad_h))
#                             right = min(w, int(max_x + pad_w))
#                             bottom = min(h, int(max_y + pad_h))
#                         else:
#                             p_left, p_top, p_right, p_bottom = map(
#                                 int, person_box[:4]
#                             )
#                             left, top, right = p_left, p_top, p_right
#                             bottom = p_top + int((p_bottom - p_top) * 0.3)
#
#                         crop = frame[top:bottom, left:right]
#                         if crop.size == 0:
#                             continue
#
#                         rgb_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
#                         crop_encodings = face_recognition.face_encodings(
#                             rgb_crop
#                         )
#
#                         is_authorized = False
#                         person_name = "Unknown Intruder"
#
#                         if len(crop_encodings) > 0 and len(known_encodings) > 0:
#                             matches = face_recognition.compare_faces(
#                                 known_encodings,
#                                 crop_encodings[0],
#                                 tolerance=0.55,
#                             )
#                             face_distances = face_recognition.face_distance(
#                                 known_encodings, crop_encodings[0]
#                             )
#
#                             if True in matches:
#                                 best_match_idx = int(np.argmin(face_distances))
#                                 is_authorized = True
#                                 person_name = known_names[best_match_idx]
#
#                         center_point = (
#                             int((left + right) / 2),
#                             int((top + bottom) / 2),
#                         )
#
#                         in_unauth_zone = is_inside_zone(
#                             center_point, unauth_zone
#                         )
#                         in_restr_zone = is_inside_zone(center_point, restr_zone)
#
#                         person_alert = False
#                         status_label = f"Authorized: {person_name}"
#
#                         # RULE 1: STRICT RESTRICTED ZONE (Alert for ANYONE)
#                         if in_restr_zone:
#                             alert_status = True
#                             person_alert = True
#                             status_label = f"CRITICAL: {person_name} in Restricted Zone!"
#                             alert_messages.append(
#                                 f"BREACH! {person_name} entered Restricted Zone"
#                             )
#
#                         # RULE 2: UNAUTHORIZED ZONE (Alert ONLY for Unknowns)
#                         elif in_unauth_zone and not is_authorized:
#                             alert_status = True
#                             person_alert = True
#                             status_label = (
#                                 f"ALERT: Unauthorized {person_name}"
#                             )
#                             alert_messages.append(
#                                 f"UNAUTHORIZED: {person_name} in Banned Area"
#                             )
#
#                         elif in_unauth_zone and is_authorized:
#                             status_label = f"Allowed: {person_name} (Banned Area Clear)"
#
#                         detections.append({
#                             "box": [left, top, right, bottom],
#                             "frame_size": [w, h],
#                             "is_authorized": is_authorized,
#                             "is_alert": person_alert,
#                             "status": status_label,
#                         })
#
#                 response_msg = (
#                     " | ".join(alert_messages)
#                     if alert_status
#                     else "Monitoring Active - Zones Normal"
#                 )
#
#                 await websocket.send_json({
#                     "camera_id": camera_id,
#                     "alert": alert_status,
#                     "message": response_msg,
#                     "detections": detections,
#                     "unauthorized_zone": unauth_zone,
#                     "restricted_zone": restr_zone,
#                 })
#
#     except WebSocketDisconnect:
#         print(f"Camera stream disconnected: {camera_id}")
#
#
# if __name__ == "__main__":
#     import uvicorn
#
#     uvicorn.run(app, host="0.0.0.0", port=8000)