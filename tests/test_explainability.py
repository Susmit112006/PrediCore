import json
import unittest

import numpy as np
import pandas as pd
from pydantic import ValidationError
from sklearn.model_selection import train_test_split

from src.app import MachineData, explanation_service, model
from src.explainability import (
    ADDITIVITY_ABS_TOLERANCE,
    NUMERICAL_FEATURES,
    RAW_FEATURES,
    TYPE_FEATURES,
    ExplanationError,
    ExplanationVerificationError,
)


class ExplainabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        dataset = pd.read_csv("data/ai4i2020.csv").drop(
            columns=["UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"]
        )
        features = dataset.drop(columns=["Machine failure"])
        targets = dataset["Machine failure"]
        _, cls.test_features, _, _ = train_test_split(
            features,
            targets,
            test_size=0.20,
            random_state=42,
            stratify=targets,
        )
        predictions = model.predict(cls.test_features)
        cls.normal_input = cls.test_features.iloc[
            [int(np.flatnonzero(predictions == 0)[0])]
        ]
        cls.failure_input = cls.test_features.iloc[
            [int(np.flatnonzero(predictions == 1)[0])]
        ]

    def test_normal_prediction_explanation(self):
        result = explanation_service.explain(self.normal_input)
        self.assertEqual(result["prediction"], 0)
        self.assertEqual(result["result"], "Normal")
        self.assertLessEqual(result["additivity_error"], ADDITIVITY_ABS_TOLERANCE)

    def test_failure_prediction_explanation(self):
        result = explanation_service.explain(self.failure_input)
        self.assertEqual(result["prediction"], 1)
        self.assertEqual(result["result"], "Failure")
        self.assertLessEqual(result["additivity_error"], ADDITIVITY_ABS_TOLERANCE)

    def test_type_contributions_are_grouped_and_sensor_names_are_mapped(self):
        transformed = np.arange(1, len(explanation_service.feature_names) + 1)
        mapped = explanation_service._map_contributions(
            self.normal_input,
            transformed,
        )

        self.assertEqual(
            [item["feature"] for item in mapped],
            ["Machine Type", *NUMERICAL_FEATURES],
        )
        self.assertEqual(
            mapped[0]["contribution"],
            sum(
                transformed[explanation_service.feature_names.index(name)]
                for name in TYPE_FEATURES
            ),
        )

    def test_explanation_values_are_finite_and_json_safe(self):
        result = explanation_service.explain(self.failure_input)
        encoded = json.dumps(result, allow_nan=False)
        self.assertTrue(encoded)
        self.assertTrue(np.isfinite(result["base_value"]))
        self.assertTrue(np.isfinite(result["predicted_failure_probability"]))
        self.assertEqual(
            len(result["feature_contributions"]),
            len(RAW_FEATURES),
        )

    def test_additivity_verification_rejects_mismatched_values(self):
        with self.assertRaises(ExplanationVerificationError):
            explanation_service.verify_additivity(0.2, [0.1], 0.8)

    def test_explain_rejects_wrong_input_schema(self):
        with self.assertRaises(ExplanationError):
            explanation_service.explain(pd.DataFrame({"Type": ["M"]}))

    def test_machine_data_validation_rejects_invalid_input(self):
        with self.assertRaises(ValidationError):
            MachineData.model_validate({
                "machine_type": "X",
                "air_temperature": 300,
                "process_temperature": 310,
                "rotational_speed": 1500,
                "torque": 40,
                "tool_wear": 100,
            })


if __name__ == "__main__":
    unittest.main()
