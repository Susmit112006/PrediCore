
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    precision_recall_curve
)

# Load and clean dataset
df = pd.read_csv("data/ai4i2020.csv")

df = df.drop(columns=[
    "UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"
])

X = df.drop(columns=["Machine failure"])
y = df["Machine failure"]

categorical_features = ["Type"]

numerical_features = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

preprocessor = ColumnTransformer([
    ("categorical", OneHotEncoder(handle_unknown="ignore"),
     categorical_features),
    ("numerical", StandardScaler(), numerical_features)
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced_subsample",
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ))
])

# First separate the final test set
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Split remaining data into training and validation
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full,
    test_size=0.25,
    random_state=42,
    stratify=y_train_full
)

# Train model
print("Training Random Forest...")
model.fit(X_train, y_train)

# Select threshold using validation data
val_prob = model.predict_proba(X_val)[:, 1]

precision, recall, thresholds = precision_recall_curve(
    y_val, val_prob
)

f1_scores = (
    2 * precision[:-1] * recall[:-1]
    / (precision[:-1] + recall[:-1] + 1e-10)
)

best_index = np.argmax(f1_scores)
best_threshold = thresholds[best_index]

print("\n===== VALIDATION RESULTS =====")
print("Selected threshold:", round(best_threshold, 4))
print("Validation precision:", round(precision[best_index], 4))
print("Validation recall:", round(recall[best_index], 4))
print("Validation F1:", round(f1_scores[best_index], 4))

# Evaluate once on untouched test set
test_prob = model.predict_proba(X_test)[:, 1]
test_pred = (test_prob >= best_threshold).astype(int)

print("\n===== FINAL TEST RESULTS =====")
print(classification_report(
    y_test,
    test_pred,
    target_names=["Normal", "Failure"],
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, test_pred))

print("\nROC-AUC:", round(roc_auc_score(y_test, test_prob), 4))

# Save model and threshold together
joblib.dump(
    {
        "model": model,
        "threshold": float(best_threshold)
    },
    "models/random_forest_tuned.joblib"
)

print("\nTuned model and threshold saved successfully!")
