"""Проверки JSON-данных и отрисовки первой вкладки веб-демо."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from webdemo import app


class EnsembleDemoTest(unittest.TestCase):
    def test_demo_contains_only_factual_expected_results(self) -> None:
        data = app.load_ensemble_demo_data()
        metrics = {item["name"]: item for item in data["metrics"]}
        study = json.loads(
            Path("logs/ensemble_cache/ensemble_study.json").read_text(
                encoding="utf-8"
            )
        )
        ranking = study["ranking_winner_selected_on_validation"]
        decision = study["decision_winner_selected_on_validation"]

        self.assertEqual(len(data["models"]), 6)
        self.assertEqual(len(data["methods"]), 6)
        self.assertEqual(len(data["showcase_cases"]), 5)
        expected = {
            "Macro-AUROC": (ranking, "auroc_macro"),
            "Exact-match": (decision, "exact_match_accuracy"),
            "Micro-F1": (decision, "f1_micro"),
            "Macro-F1": (decision, "f1_macro"),
        }
        for label, (method, metric) in expected.items():
            self.assertAlmostEqual(
                metrics[label]["ensemble"],
                study["test_metrics"][method][metric],
            )
        self.assertEqual(
            [model["name"] for model in data["models"]],
            [
                "improved_densenet169",
                "baseline_densenet121",
                "improved_effnetv2_s",
                "modern_mambaout_femto",
                "modern_rapidnet_ti",
                "modern_pe_core_tiny",
            ],
        )

    def test_all_showcase_images_and_model_votes_exist(self) -> None:
        for case in app.ENSEMBLE_DATA["showcase_cases"]:
            self.assertTrue(Path(app.resolve_path(case["image_path"])).exists())
            self.assertEqual(len(case["models"]), 6)
            self.assertEqual(
                sum(model["vote"] for model in case["models"]),
                case["votes_positive"],
            )

    def test_render_showcase_returns_six_rows_without_model_loading(self) -> None:
        image_path, votes, summary = app.render_showcase(app.CASE_LABELS[0])

        self.assertTrue(Path(image_path).exists())
        self.assertEqual(votes.shape, (6, 4))
        self.assertIn("Большинство исправило", summary)
        self.assertIsNone(app._predictor)

    def test_showcase_image_label_contains_selected_pathology(self) -> None:
        image_update, _, _ = app.update_showcase(app.CASE_LABELS[3])
        pathology = app.ENSEMBLE_DATA["showcase_cases"][3]["class"]

        self.assertIn(pathology, image_update["label"])
        self.assertIn("выбранная патология", image_update["label"])

    def test_showcase_and_overview_documents(self) -> None:
        showcase = Path("reports/ensemble_showcase.md").read_text(encoding="utf-8")
        overview = Path("reports/overview.md").read_text(encoding="utf-8")

        self.assertIn("Macro-AUROC", showcase)
        self.assertIn("Micro-F1", showcase)
        self.assertIn("MambaOut-Femto", showcase)
        self.assertIn("RapidNet-Ti", showcase)
        self.assertIn("PE-Core-T/16", showcase)
        self.assertIn("bootstrap CI", showcase)

        self.assertIn("Macro-F1", overview)
        self.assertIn("MambaOut-Femto", overview)
        self.assertIn("RapidNet-Ti", overview)
        self.assertIn("PE-Core-T/16", overview)
        self.assertNotIn("94%", overview)
        self.assertNotIn("ИИ-агент", overview)
        self.assertFalse(Path("reports/ensemble_demo.md").exists())


if __name__ == "__main__":
    unittest.main()
