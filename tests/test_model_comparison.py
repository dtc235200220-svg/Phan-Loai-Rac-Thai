"""Kiểm tra tính nhất quán và tránh so sánh kết quả khác điều kiện."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from project_config import CONFIG, model_config, model_weights, project_path
from src.benchmark import benchmark
from src.comparison import model_summaries, read_test_metrics, training_history
from src.evaluation import evaluate_model


class ModelRegistryTests(unittest.TestCase):
    def test_registry_preserves_default_and_separates_artifacts(self):
        self.assertEqual(model_config()["id"], "yolo11n")
        paths = []
        for model_id in CONFIG["models"]:
            selected = model_config(model_id)
            self.assertTrue(model_weights(model_id).is_file())
            self.assertNotEqual(selected["artifact_dir"], selected["test_dir"])
            paths.append(selected["artifact_dir"])
            self.assertEqual(len(training_history(model_id)), 50)
        self.assertEqual(len(set(paths)), 3)
        with self.assertRaises(ValueError):
            model_config("../../other")

    def test_checkpoints_match_recorded_training_architectures(self):
        import yaml
        for model_id in CONFIG["models"]:
            selected = model_config(model_id)
            args_path = project_path(selected["artifact_dir"]) / "args.yaml"
            args = yaml.safe_load(args_path.read_text(encoding="utf-8"))
            self.assertEqual(args["model"], selected["pretrained"])

    def test_comparison_rejects_stale_or_different_conditions(self):
        records = {}
        for model_id in CONFIG["models"]:
            records[model_id] = dict(checkpoint_sha256="current", benchmark_id="same-run",
                                     dataset={"sha256": "same-data"},
                                     settings={"batch": 1}, hardware={"device": "cpu"})
        with patch("src.comparison.file_sha256", return_value="current"), \
             patch("src.comparison.read_test_metrics", side_effect=lambda key: records[key]):
            self.assertTrue(model_summaries()["test_comparable"])
            records["yolov8n"]["settings"]["batch"] = 4
            self.assertFalse(model_summaries()["test_comparable"])
            records["yolov8n"]["settings"]["batch"] = 1
            records["yolov8n"]["checkpoint_sha256"] = "old-checkpoint"
            self.assertFalse(model_summaries()["test_comparable"])
            records["yolov8n"]["checkpoint_sha256"] = "current"
            records["yolov8n"]["benchmark_id"] = None
            self.assertFalse(model_summaries()["test_comparable"])

    def test_failed_benchmark_keeps_previous_published_report(self):
        with tempfile.TemporaryDirectory(dir=project_path("tests")) as temp:
            root = Path(temp)
            old = root / "latest.json"
            old.write_text('{"previous": true}', encoding="utf-8")
            with patch("src.benchmark.project_path", return_value=root), \
                 patch("src.benchmark.dataset_manifest", return_value={"sha256": "data"}), \
                 patch("src.benchmark.evaluate_model", side_effect=[{}, RuntimeError("failed model")]):
                with self.assertRaisesRegex(RuntimeError, "failed model"):
                    benchmark(list(CONFIG["models"]), "cpu", 640, 1, 0)
            self.assertEqual(json.loads(old.read_text()), {"previous": True})

    def test_deployment_override_uses_its_own_test_metrics(self):
        with tempfile.TemporaryDirectory(dir=project_path("tests")) as temp:
            self.assertIsNone(read_test_metrics("yolo11n", artifact_dir=temp))
            (Path(temp) / "test_metrics.json").write_text('{"override": true}', encoding="utf-8")
            self.assertEqual(read_test_metrics("yolo11n", artifact_dir=temp), {"override": True})

    def test_evaluation_maps_sparse_class_metrics_correctly(self):
        import torch

        class FakeModel:
            names = dict(enumerate(CONFIG["dataset"]["classes"]))
            model = SimpleNamespace(parameters=lambda: [])

            def add_callback(self, event, callback):
                self.callback = callback

            def val(self, **kwargs):
                self.callback(SimpleNamespace(seen=3, device=torch.device("cpu")))
                box = SimpleNamespace(ap_class_index=[0, 2],
                                      class_result=lambda index: ([0.8, 0.7, 0.6, 0.5], [0.4, 0.3, 0.2, 0.1])[index],
                                      mp=0.6, mr=0.5, map50=0.4, map=0.3)
                return SimpleNamespace(box=box, nt_per_class=[2, 0, 1, 0, 0], speed={})

        with tempfile.TemporaryDirectory(dir=project_path("tests")) as temp, patch("ultralytics.YOLO", return_value=FakeModel()):
            result = evaluate_model(output=Path(temp) / "metrics.json", dataset={"images": 3})
        self.assertIsNone(result["per_class"][1]["precision"])
        self.assertEqual(result["per_class"][2]["precision"], 0.4)
        self.assertEqual(result["per_class"][2]["map50_95"], 0.1)


if __name__ == "__main__":
    unittest.main()
