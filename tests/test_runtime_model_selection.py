"""Chọn model riêng cho ảnh, webcam và job video."""

from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app import server
from project_config import CONFIG, project_path


class RuntimeModelSelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Không chạy lifespan: kiểm tra pipeline webcam bằng frame mẫu, không mở phần cứng.
        cls.client = TestClient(server.app)
        cls.sample = project_path("app/static/test6class/plastic.jpg").read_bytes()

    @classmethod
    def tearDownClass(cls):
        server._select_camera_model(CONFIG["project"]["default_model"])
        with server._raw_lock:
            server._latest_raw = None
        cls.client.close()

    def test_each_image_selection_uses_the_requested_checkpoint(self):
        for model_id, selected in CONFIG["models"].items():
            with server._model_lock:
                candidate = server._get_runtime_model(model_id)
            with patch.object(candidate, "predict", wraps=candidate.predict) as predict:
                response = self.client.post("/api/predict-image", params={"model_id": model_id},
                                            files={"file": ("sample.jpg", self.sample, "image/jpeg")})
            self.assertEqual(response.status_code, 200, response.text[:200])
            self.assertEqual(response.json()["model_id"], model_id)
            self.assertEqual(response.json()["model_name"], selected["name"])
            predict.assert_called_once()
        # Đổi model của ảnh không làm đổi mặc định.
        self.assertIs(server._runtime_models[CONFIG["project"]["default_model"]], server.model)

    def test_webcam_model_change_clears_old_frame_and_uses_selected_model(self):
        for model_id, selected in CONFIG["models"].items():
            response = self.client.post("/api/camera-model", params={"model_id": model_id})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["model_name"], selected["name"])
            self.assertEqual(self.client.get("/api/cam-stats").json()["model_id"], model_id)
            with server._raw_lock:
                server._latest_raw = cv2.imdecode(np.frombuffer(self.sample, dtype="uint8"), cv2.IMREAD_COLOR)
            candidate = server._runtime_models[model_id]
            with patch.object(candidate, "predict", wraps=candidate.predict) as predict:
                result = self.client.get("/api/cam-debug")
            self.assertEqual(result.status_code, 200)
            self.assertEqual(result.json()["model_id"], model_id)
            predict.assert_called_once()
        old_id = server._camera_model_id
        with server._ann_lock:
            server._latest_ann = np.zeros((8, 8, 3), dtype="uint8")
        new_id = next(key for key in CONFIG["models"] if key != old_id)
        self.client.post("/api/camera-model", params={"model_id": new_id})
        with server._ann_lock:
            self.assertIsNone(server._latest_ann)

    def test_bad_model_rejected_before_processing_or_cancelling_jobs(self):
        for route in ("/api/predict-image", "/api/upload-video", "/api/camera-model"):
            response = self.client.post(route, params={"model_id": "unknown"},
                                        files={"file": ("sample.mp4", b"invalid", "video/mp4")})
            self.assertEqual(response.status_code, 400)
        with patch("app.server.model_weights", return_value=Path("missing-checkpoint.pt")):
            response = self.client.post("/api/camera-model?model_id=yolov8n")
            self.assertEqual(response.status_code, 503)

    def test_video_uses_selected_model_for_entire_job(self):
        with tempfile.TemporaryDirectory(dir=project_path("tests")) as temp:
            root = Path(temp)
            uploads, outputs = root / "uploads", root / "outputs"
            uploads.mkdir()
            outputs.mkdir()
            video_path = root / "sample.avi"
            frame = cv2.resize(cv2.imdecode(np.frombuffer(self.sample, dtype="uint8"), cv2.IMREAD_COLOR), (160, 160))
            writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 160))
            self.assertTrue(writer.isOpened())
            for _ in range(6):
                writer.write(frame)
            writer.release()
            video_bytes = video_path.read_bytes()
            with patch.object(server, "VIDEO_UPLOAD_DIR", str(uploads)), \
                 patch.object(server, "VIDEO_OUTPUT_DIR", str(outputs)):
                for model_id in CONFIG["models"]:
                    with server._model_lock:
                        candidate = server._get_runtime_model(model_id)
                    job_id = None
                    with patch.object(candidate, "predict", wraps=candidate.predict) as predict:
                        response = self.client.post("/api/upload-video", params={"model_id": model_id},
                                                    files={"file": ("sample.avi", video_bytes, "video/avi")})
                        self.assertEqual(response.status_code, 200)
                        job_id = response.json()["job_id"]
                        try:
                            other_id = next(key for key in CONFIG["models"] if key != model_id)
                            self.client.post("/api/camera-model", params={"model_id": other_id})
                            deadline = time.monotonic() + 20
                            while time.monotonic() < deadline:
                                job = self.client.get(f"/api/video-status/{job_id}").json()
                                if job["status"] != "processing":
                                    break
                                time.sleep(0.05)
                            self.assertEqual(job["status"], "done", job)
                            self.assertEqual(job["model_id"], model_id)
                            self.assertGreater(predict.call_count, 0)
                            self.assertEqual(job["processed_frames"], 6)
                            self.assertTrue((outputs / f"{job_id}_annotated.mp4").is_file())
                        finally:
                            with server._video_jobs_lock:
                                if server._video_jobs.get(job_id, {}).get("status") == "processing":
                                    server._video_jobs[job_id]["cancel_requested"] = True
                                else:
                                    server._video_jobs.pop(job_id, None)


if __name__ == "__main__":
    unittest.main()
