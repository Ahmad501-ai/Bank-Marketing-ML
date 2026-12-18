"""UI regression checks. Run python test_streamlit.py after installing requirements.txt."""
import json
import unittest

from streamlit.testing.v1 import AppTest

from common import ROOT
from prediction import predict_customer, schema


class StreamlitTests(unittest.TestCase):
    def setUp(self):
        self.app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        self.assertFalse(self.app.exception)

    def click(self, label):
        next(b for b in self.app.button if b.label == label).click().run()
        self.assertFalse(self.app.exception)

    def assert_prediction(self, expected):
        self.assertFalse(self.app.error)
        metrics = {m.label: m.value for m in self.app.metric}
        self.assertEqual(metrics["Predicted class"], expected["prediction"])
        self.assertEqual(metrics["Uncalibrated score"], f"{expected['score']:.3f}")
        self.assertEqual(metrics["Threshold"], f"{expected['threshold']:.2f}")

    def test_default_prediction(self):
        s = schema()
        self.click("Predict subscription")
        self.assert_prediction(predict_customer({**s["numeric_defaults"], **s["categorical_defaults"]}))

    def test_saved_profiles(self):
        examples = json.loads((ROOT / "demo_examples.json").read_text())
        for label, example in zip(["No prior contact", "Prior campaign success"], examples, strict=True):
            with self.subTest(profile=label):
                self.click(label)
                self.assertFalse(self.app.metric)
                self.click("Predict subscription")
                self.assert_prediction(example["result"])

    def test_change_clears_prediction_and_reset_restores_defaults(self):
        self.click("Prior campaign success")
        self.click("Predict subscription")
        self.app.number_input(key="age").set_value(41).run()
        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.metric)
        self.click("Reset to defaults")
        self.assertFalse(self.app.metric)
        s = schema()
        for key, value in {**s["numeric_defaults"], **s["categorical_defaults"]}.items():
            self.assertEqual(self.app.session_state[key], value)

    def test_inconsistent_campaign_shows_error_and_recovers(self):
        self.click("Reset to defaults")
        self.app.selectbox(key="pdays").select(3).run()
        self.click("Predict subscription")
        self.assertEqual(len(self.app.error), 1)
        self.assertFalse(self.app.metric)
        self.click("Reset to defaults")
        self.assertFalse(self.app.error)
        self.click("Predict subscription")
        self.assertEqual(len(self.app.metric), 3)

    def test_dashboard_metrics_and_all_rankings(self):
        page = AppTest.from_file(str(ROOT / "pages/1_Model_Performance.py"), default_timeout=30).run()
        self.assertFalse(page.exception)
        report = json.loads((ROOT / "reports/final_test_evaluation.json").read_text())
        for metric in page.metric:
            self.assertEqual(metric.value, f"{report['test_metrics'][metric.label]:.2%}")
        for name in ["F1", "Precision", "Recall", "Accuracy", "ROC-AUC"]:
            with self.subTest(metric=name):
                page.selectbox[0].select(name).run()
                self.assertFalse(page.exception)
                rows = page.dataframe[0].value
                self.assertEqual(len(rows), 5)
                self.assertTrue(rows[name].is_monotonic_decreasing)


if __name__ == "__main__":
    unittest.main(verbosity=2)
