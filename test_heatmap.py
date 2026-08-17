"""Automated integration test for spatial movement tracking and heatmap generation."""
import asyncio
from datetime import datetime, timedelta
import io
import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.main import app
from app.services.movement_service import get_movement_service


def test_heatmap_integration():
    """Integration test suite for movement tracking and /generate-heatmap endpoint."""
    client = TestClient(app)
    movement_svc = get_movement_service()

    camera_id = "cam_test_01"
    now = datetime.utcnow()

    print("=== Step 1: Inserting Synthetic Movement Records ===")
    # Insert synthetic tracks:
    # Cluster 1: Authorized User 'Pooya' around (200, 200)
    for i in range(15):
        asyncio.run(
            movement_svc.record_movement(
                camera_id=camera_id,
                person_name="Pooya",
                is_authorized=True,
                x=200 + (i % 5) * 5,
                y=200 + (i // 5) * 5,
            )
        )

    # Cluster 2: Authorized Admin 'Hesam' around (400, 300)
    for i in range(20):
        asyncio.run(
            movement_svc.record_movement(
                camera_id=camera_id,
                person_name="Hesam",
                is_authorized=True,
                x=400 + (i % 5) * 6,
                y=300 + (i // 5) * 6,
            )
        )

    # Cluster 3: Unknown Intruder around (100, 350)
    for i in range(25):
        asyncio.run(
            movement_svc.record_movement(
                camera_id=camera_id,
                person_name="Unknown Intruder",
                is_authorized=False,
                x=100 + (i % 5) * 4,
                y=350 + (i // 5) * 4,
            )
        )

    print("Inserted 60 synthetic movement records across 3 clusters.")

    print("\n=== Step 2: Query /generate-heatmap - All Movements ===")
    resp_all = client.get(f"/generate-heatmap?camera_id={camera_id}&width=640&height=480")
    assert resp_all.status_code == 200, f"Expected 200, got {resp_all.status_code}"
    assert resp_all.headers["content-type"] == "image/png"

    # Decode PNG
    nparr = np.frombuffer(resp_all.content, np.uint8)
    img_all = cv2.imdecode(nparr, cv2.IMREAD_UNCHANGED)
    assert img_all is not None, "Failed to decode PNG image"
    assert img_all.shape == (480, 640, 4), f"Expected 4-channel BGRA (480, 640, 4), got {img_all.shape}"
    # Verify non-zero alpha values exist
    alpha_all = img_all[:, :, 3]
    assert np.max(alpha_all) > 0, "Expected non-zero alpha in active movement areas"
    print(f"All Movements Heatmap verified: Shape={img_all.shape}, Max Alpha={np.max(alpha_all)}")

    print("\n=== Step 3: Query /generate-heatmap - Only Unauthorized Intruders ===")
    resp_unauth = client.get(f"/generate-heatmap?camera_id={camera_id}&only_unauthorized=true&width=640&height=480")
    assert resp_unauth.status_code == 200
    img_unauth = cv2.imdecode(np.frombuffer(resp_unauth.content, np.uint8), cv2.IMREAD_UNCHANGED)
    assert img_unauth.shape == (480, 640, 4)
    # The cluster at (100, 350) should be active, but (400, 300) should be transparent (alpha=0)
    assert img_unauth[350, 100, 3] > 0, "Intruder cluster should have alpha > 0"
    assert img_unauth[300, 400, 3] == 0, "Authorized cluster should be transparent in unauthorized filter"
    print("Intruders-Only Heatmap verified: Correct spatial isolation.")

    print("\n=== Step 4: Query /generate-heatmap - Filter by Person 'Pooya' ===")
    resp_pooya = client.get(f"/generate-heatmap?camera_id={camera_id}&person_name=pooya&width=640&height=480")
    assert resp_pooya.status_code == 200
    img_pooya = cv2.imdecode(np.frombuffer(resp_pooya.content, np.uint8), cv2.IMREAD_UNCHANGED)
    assert img_pooya[200, 200, 3] > 0, "Pooya cluster should have alpha > 0"
    assert img_pooya[350, 100, 3] == 0, "Intruder cluster should be transparent in Pooya filter"
    print("Person-Specific Heatmap verified: Correct person isolation.")

    print("\n=== Step 5: Query /generate-heatmap - Empty Result (Transparent PNG) ===")
    resp_empty = client.get(f"/generate-heatmap?camera_id=nonexistent_cam&width=320&height=240")
    assert resp_empty.status_code == 200
    img_empty = cv2.imdecode(np.frombuffer(resp_empty.content, np.uint8), cv2.IMREAD_UNCHANGED)
    assert img_empty.shape == (240, 320, 4)
    assert np.all(img_empty[:, :, 3] == 0), "Empty query should yield 100% transparent PNG"
    print("Empty Result Heatmap verified: 100% transparent BGRA PNG.")

    print("\n=== Step 6: Query /api/generate-heatmap (Prefixed Endpoint) ===")
    resp_api = client.get(f"/api/generate-heatmap?camera_id={camera_id}&width=640&height=480")
    assert resp_api.status_code == 200
    print("Prefixed endpoint /api/generate-heatmap verified: 200 OK.")

    print("\n==================================================")
    print("ALL HEATMAP INTEGRATION TESTS PASSED SUCCESSFULLY!")
    print("==================================================")


if __name__ == "__main__":
    test_heatmap_integration()
