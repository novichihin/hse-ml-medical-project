"""Проверки JSON-данных и отрисовки первой вкладки веб-демо."""

from __future__ import annotations

import unittest
from pathlib import Path

from webdemo import app


class EnsembleDemoTest(unittest.TestCase):
    def test_demo_contains_only_factual_expected_results(self) -> None:
        data = app.load_ensemble_demo_data()
        metrics = {item["name"]: item for item in data["metrics"]}

        self.assertEqual(len(data["models"]), 5)
        self.assertEqual(len(data["methods"]), 6)
        self.assertEqual(len(data["showcase_cases"]), 5)
        self.assertAlmostEqual(metrics["Macro-AUROC"]["ensemble"], 0.7650568640)
        self.assertAlmostEqual(metrics["Exact-match"]["ensemble"], 0.3550295858)
        self.assertAlmostEqual(metrics["Micro-F1"]["ensemble"], 0.2855464160)
        self.assertAlmostEqual(metrics["Macro-F1"]["ensemble"], 0.1928935791)

    def test_all_showcase_images_and_model_votes_exist(self) -> None:
        for case in app.ENSEMBLE_DATA["showcase_cases"]:
            self.assertTrue(Path(app.resolve_path(case["image_path"])).exists())
            self.assertEqual(len(case["models"]), 5)
            self.assertEqual(
                sum(model["vote"] for model in case["models"]),
                case["votes_positive"],
            )

    def test_render_showcase_returns_five_rows_without_model_loading(self) -> None:
        image_path, votes, summary = app.render_showcase(app.CASE_LABELS[0])

        self.assertTrue(Path(image_path).exists())
        self.assertEqual(votes.shape, (5, 4))
        self.assertIn("Большинство исправило", summary)
        self.assertIsNone(app._predictor)

    def test_showcase_image_label_contains_selected_pathology(self) -> None:
        image_update, _, _ = app.update_showcase(app.CASE_LABELS[3])

        self.assertIn("Consolidation", image_update["label"])
        self.assertIn("выбранная патология", image_update["label"])

    def test_showcase_and_overview_documents(self) -> None:
        showcase = Path("reports/ensemble_showcase.md").read_text(encoding="utf-8")
        overview = Path("reports/overview.md").read_text(encoding="utf-8")

        self.assertIn("0,7304", showcase)
        self.assertIn("31,4%", showcase)
        self.assertIn("35,5%", showcase)
        self.assertIn("0,7651", showcase)
        self.assertIn("Bootstrap-интервалы", showcase)
        self.assertIn("overview.md", showcase)

        self.assertIn("macro-F1", overview)
        self.assertNotIn("94%", overview)
        self.assertNotIn("ИИ-агент", overview)
        self.assertFalse(Path("reports/ensemble_demo.md").exists())


if __name__ == "__main__":
    unittest.main()
