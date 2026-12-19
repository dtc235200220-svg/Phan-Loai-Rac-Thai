"""Smoke tests API với ba checkpoint thật và một ảnh mẫu."""

from __future__ import annotations

import base64
import io
import unittest

from fastapi.testclient import TestClient
from PIL import Image

from app.server import app, model
from project_config import CONFIG, project_path


class ComparisonApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    @classmethod
    def tearDownClass(cls):
        cls.client.close()

    def test_page_and_per_model_stats_and_artifacts(self):
        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertIn('id="tab-compare"', page.text)
        self.assertNotIn("{{ primary_model }}", page.text)
        for model_id, selected in CONFIG["models"].items():
            response = self.client.get("/api/training-stats", params={"model_id": model_id})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["model"], selected["name"])
            self.assertEqual(response.json()["total_epochs"], 50)
            artifact = self.client.get("/api/training-artifact/results.png", params={"model_id": model_id})
            self.assertEqual(artifact.status_code, 200)
            self.assertEqual(artifact.headers["content-type"], "image/png")
        self.assertEqual(self.client.get("/api/training-stats?model_id=unknown").status_code, 400)
        self.assertEqual(self.client.get("/api/training-artifact/best.pt").status_code, 404)

    def test_models_list(self):
        response = self.client.get("/api/models")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["default_model"], "yolo11n")
        self.assertEqual(len(response.json()["models"]), 3)
        self.assertTrue(all(row["available"] for row in response.json()["models"]))

    def test_same_image_runs_all_three_without_changing_primary(self):
        image_path = project_path("app/static/test6class/plastic.jpg")
        primary = model
        response = self.client.post("/api/compare-image", files={"file": ("sample.jpg", image_path.read_bytes(), "image/jpeg")})
        self.assertEqual(response.status_code, 200, response.text[:500])
        data = response.json()
        self.assertEqual(data["settings"]["device"], "cpu")
        self.assertEqual(data["settings"]["imgsz"], 640)
        self.assertEqual({row["id"] for row in data["results"]}, set(CONFIG["models"]))
        for row in data["results"]:
            self.assertNotIn("error", row)
            self.assertEqual(row["count"], len(row["detections"]))
            Image.open(io.BytesIO(base64.b64decode(row["image_b64"]))).verify()
            self.assertTrue(all(item["label"] in CONFIG["dataset"]["classes"] for item in row["detections"]))
        from app.server import model as after
        self.assertIs(after, primary)
        prediction = self.client.post("/api/predict-image", files={"file": ("sample.jpg", image_path.read_bytes(), "image/jpeg")})
        self.assertEqual(prediction.status_code, 200)

    def test_invalid_comparison_upload_is_rejected(self):
        response = self.client.post("/api/compare-image", files={"file": ("bad.jpg", b"not an image", "image/jpeg")})
        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()
