import math
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import train_test_split


BACKGROUND_SAMPLE_SIZE = 100
BACKGROUND_RANDOM_STATE = 42
ADDITIVITY_ABS_TOLERANCE = 1e-10

RAW_FEATURES = (
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
)

NUMERICAL_FEATURES = RAW_FEATURES[1:]
TYPE_FEATURES = (
    "categorical__Type_H",
    "categorical__Type_L",
    "categorical__Type_M",
)

DATASET_DROP_COLUMNS = (
    "UDI",
    "Product ID",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
)

EXPLANATION_NOTICE = (
    "SHAP values are model feature contributions, not real-world causes or "
    "guarantees. This experimental model uses the AI4I 2020 synthetic dataset "
    "and is not validated for real-world industrial use."
)


class ExplanationError(Exception):
    """Raised when an explanation cannot be safely produced."""


class ExplanationVerificationError(ExplanationError):
    """Raised when SHAP contributions do not reconstruct the model output."""


def _load_background_data(preprocessor, dataset_path=None):
    if dataset_path is None:
        dataset_path = (
            Path(__file__).resolve().parents[1] / "data" / "ai4i2020.csv"
        )

    dataset = pd.read_csv(dataset_path).drop(columns=list(DATASET_DROP_COLUMNS))
    features = dataset.drop(columns=["Machine failure"])
    targets = dataset["Machine failure"]

    training_features, _, _, _ = train_test_split(
        features,
        targets,
        test_size=0.20,
        random_state=BACKGROUND_RANDOM_STATE,
        stratify=targets,
    )
    reference_sample = training_features.sample(
        n=BACKGROUND_SAMPLE_SIZE,
        random_state=BACKGROUND_RANDOM_STATE,
    )
    return preprocessor.transform(reference_sample)


class ExplanationService:
    def __init__(self, model, dataset_path=None):
        try:
            self.preprocessor = model.named_steps["preprocessor"]
            self.classifier = model.named_steps["classifier"]
        except (AttributeError, KeyError) as exc:
            raise ExplanationError(
                "The loaded model must be a fitted preprocessing and "
                "Random Forest pipeline."
            ) from exc

        self.model = model
        self.feature_names = tuple(self.preprocessor.get_feature_names_out())
        self._validate_feature_names()

        class_indices = np.flatnonzero(self.classifier.classes_ == 1)
        if len(class_indices) != 1:
            raise ExplanationError(
                "The loaded classifier does not contain exactly one "
                "machine-failure class."
            )
        self.failure_class_index = int(class_indices[0])

        background = _load_background_data(self.preprocessor, dataset_path)
        self.explainer = shap.ExactExplainer(
            self.classifier.predict_proba,
            background,
            feature_names=self.feature_names,
        )

    def _validate_feature_names(self):
        expected = set(TYPE_FEATURES)
        expected.update(f"numerical__{name}" for name in NUMERICAL_FEATURES)
        if set(self.feature_names) != expected:
            raise ExplanationError(
                "The fitted preprocessor feature names do not match the "
                "expected AI4I 2020 sensor inputs."
            )

    def _map_contributions(self, raw_input, transformed_contributions):
        contributions_by_name = dict(
            zip(self.feature_names, transformed_contributions)
        )
        mapped = [
            {
                "feature": "Machine Type",
                "value": str(raw_input["Type"].iloc[0]),
                "contribution": math.fsum(
                    contributions_by_name[name] for name in TYPE_FEATURES
                ),
            }
        ]
        for feature in NUMERICAL_FEATURES:
            mapped.append(
                {
                    "feature": feature,
                    "value": float(raw_input[feature].iloc[0]),
                    "contribution": contributions_by_name[
                        f"numerical__{feature}"
                    ],
                }
            )
        return mapped

    @staticmethod
    def verify_additivity(base_value, contributions, predicted_probability):
        values = [base_value, predicted_probability, *contributions]
        if not all(math.isfinite(value) for value in values):
            raise ExplanationVerificationError(
                "The SHAP explanation contains non-finite values; no "
                "explanation was returned."
            )

        reconstructed_probability = math.fsum([base_value, *contributions])
        absolute_error = abs(
            reconstructed_probability - predicted_probability
        )
        if absolute_error > ADDITIVITY_ABS_TOLERANCE:
            raise ExplanationVerificationError(
                "SHAP additivity verification failed: absolute error "
                f"{absolute_error:.12g} exceeds the documented tolerance "
                f"{ADDITIVITY_ABS_TOLERANCE:.1e}; no explanation was returned."
            )
        return absolute_error

    def explain(self, raw_input):
        if tuple(raw_input.columns) != RAW_FEATURES or len(raw_input) != 1:
            raise ExplanationError(
                "Explanation input must contain one row with the six "
                "validated MachineData features in their expected order."
            )

        transformed = self.preprocessor.transform(raw_input)
        shap_result = self.explainer(transformed, silent=True)
        shap_values = np.asarray(shap_result.values, dtype=np.float64)
        base_values = np.asarray(shap_result.base_values, dtype=np.float64)

        expected_shape = (
            1,
            len(self.feature_names),
            len(self.classifier.classes_),
        )
        if shap_values.shape != expected_shape or base_values.shape != (
            1,
            len(self.classifier.classes_),
        ):
            raise ExplanationError(
                "SHAP returned an unexpected output shape; no explanation "
                "was returned."
            )
        if (
            not np.isfinite(shap_values).all()
            or not np.isfinite(base_values).all()
        ):
            raise ExplanationVerificationError(
                "SHAP returned non-finite values; no explanation was returned."
            )

        class_index = self.failure_class_index
        failure_probability = float(
            self.model.predict_proba(raw_input)[0, class_index]
        )
        prediction = int(self.model.predict(raw_input)[0])
        base_value = float(base_values[0, class_index])
        transformed_contributions = [
            float(value)
            for value in shap_values[0, :, class_index]
        ]
        feature_contributions = self._map_contributions(
            raw_input,
            transformed_contributions,
        )
        additivity_error = self.verify_additivity(
            base_value,
            [item["contribution"] for item in feature_contributions],
            failure_probability,
        )

        return {
            "prediction": prediction,
            "result": "Failure" if prediction == 1 else "Normal",
            "base_value": base_value,
            "predicted_failure_probability": failure_probability,
            "feature_contributions": feature_contributions,
            "additivity_error": additivity_error,
            "explanation_method": "SHAP ExactExplainer",
            "notice": EXPLANATION_NOTICE,
        }
