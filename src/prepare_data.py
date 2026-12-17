
import pandas as pd

# Load original dataset
df = pd.read_csv("data/ai4i2020.csv")

# Remove identifiers and failure-mode columns
drop_columns = [
    "UDI",
    "Product ID",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF"
]

df_clean = df.drop(columns=drop_columns)

# Separate features and target
X = df_clean.drop(columns=["Machine failure"])
y = df_clean["Machine failure"]

print("===== CLEAN DATASET =====")
print(df_clean.head())

print("\nFeature shape:", X.shape)
print("Target shape:", y.shape)

print("\nFeatures:")
print(X.columns.tolist())

print("\nTarget distribution:")
print(y.value_counts())
