import importlib
import json
import subprocess
from pathlib import Path
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from time import sleep
from unittest.mock import patch

import numpy as np
import pandas as pd
from pydantic import ValidationError
from sklearn.model_selection import train_test_split

from src.app import (
    MachineData,
    _parse_cors_allowed_origins,
    get_explanation_service,
    model,
    predict,
)

import src.explainability as explainability_module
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
        cls.explanation_service = get_explanation_service()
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

    def test_explainability_is_not_loaded_during_app_import(self):
        script = (
            "import importlib, sys\n"
            "importlib.import_module('src.app')\n"
            "print('EXPLAINABILITY_IMPORTED=' + "
            "str('src.explainability' in sys.modules))\n"
        )
        result = subprocess.run(
            [sys.executable, "-B", "-c", script],
            cwd=Path(__file__).resolve().parents[1],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertIn("EXPLAINABILITY_IMPORTED=False", result.stdout.splitlines())

    def test_explanation_service_is_cached(self):
        self.assertIs(get_explanation_service(), self.explanation_service)

    def test_explanation_service_initializes_once_concurrently(self):
        app_module = importlib.import_module("src.app")
        previous_service = app_module._explanation_service
        service = object()
        call_count = 0
        call_count_lock = Lock()

        def create_service(_model):
            nonlocal call_count
            with call_count_lock:
                call_count += 1
            sleep(0.01)
            return service

        try:
            with patch.object(
                explainability_module,
                "ExplanationService",
                side_effect=create_service,
            ):
                app_module._explanation_service = None
                with ThreadPoolExecutor(max_workers=8) as executor:
                    services = list(
                        executor.map(
                            lambda _: get_explanation_service(),
                            range(16),
                        )
                    )
        finally:
            app_module._explanation_service = previous_service

        self.assertEqual(call_count, 1)
        self.assertTrue(all(result is service for result in services))

    def test_cors_origins_default_trim_and_reject_wildcards(self):
        default = ["http://localhost:5173"]
        self.assertEqual(_parse_cors_allowed_origins(None), default)
        self.assertEqual(_parse_cors_allowed_origins(" , \t "), default)
        self.assertEqual(
            _parse_cors_allowed_origins(
                " https://predicore.example, , https://www.predicore.example "
            ),
            ["https://predicore.example", "https://www.predicore.example"],
        )
        with self.assertRaises(ValueError):
            _parse_cors_allowed_origins("https://predicore.example, *")

    def test_prediction_does_not_initialize_explanation_service(self):
        data = MachineData(
            machine_type="M",
            air_temperature=300,
            process_temperature=310,
            rotational_speed=1500,
            torque=40,
            tool_wear=100,
        )
        with patch(
            "src.app.get_explanation_service",
            side_effect=AssertionError("Prediction must not initialize SHAP."),
        ):
            result = predict(data)

        self.assertIn("failure_probability", result)

    def test_normal_prediction_explanation(self):
        result = self.explanation_service.explain(self.normal_input)
        self.assertEqual(result["prediction"], 0)
        self.assertEqual(result["result"], "Normal")
        self.assertLessEqual(result["additivity_error"], ADDITIVITY_ABS_TOLERANCE)

    def test_failure_prediction_explanation(self):
        result = self.explanation_service.explain(self.failure_input)
        self.assertEqual(result["prediction"], 1)
        self.assertEqual(result["result"], "Failure")
        self.assertLessEqual(result["additivity_error"], ADDITIVITY_ABS_TOLERANCE)

    def test_type_contributions_are_grouped_and_sensor_names_are_mapped(self):
        transformed = np.arange(1, len(self.explanation_service.feature_names) + 1)
        mapped = self.explanation_service._map_contributions(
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
                transformed[self.explanation_service.feature_names.index(name)]
                for name in TYPE_FEATURES
            ),
        )

    def test_explanation_values_are_finite_and_json_safe(self):
        result = self.explanation_service.explain(self.failure_input)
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
            self.explanation_service.verify_additivity(0.2, [0.1], 0.8)

    def test_explain_rejects_wrong_input_schema(self):
        with self.assertRaises(ExplanationError):
            self.explanation_service.explain(pd.DataFrame({"Type": ["M"]}))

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
