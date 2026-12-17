
import pandas as pd

# Load dataset
df = pd.read_csv("data/ai4i2020.csv")

# Display basic information
print("\n===== FIRST 5 ROWS =====")
print(df.head())

print("\n===== DATASET SHAPE =====")
print(df.shape)

print("\n===== COLUMN NAMES =====")
print(df.columns.tolist())

print("\n===== DATA TYPES =====")
print(df.dtypes)

print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

print("\n===== DUPLICATE ROWS =====")
print(df.duplicated().sum())
print("\n===== MACHINE FAILURE DISTRIBUTION =====")

print(df["Machine failure"].value_counts())

print("\n===== FAILURE PERCENTAGE =====")

print(
    df["Machine failure"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)