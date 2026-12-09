import pandas as pd
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# ------------------------------------------------------------------
# 1. Load the original data
# ------------------------------------------------------------------
data_path = Path(__file__).resolve().parent.parent / "data" / "online_shoppers_intention.csv"
df = pd.read_csv(data_path)

print("Original shape:", df.shape)
print("\nMissing values:")
print(df.isnull().sum())

# ------------------------------------------------------------------
# 2. Data Cleaning
# ------------------------------------------------------------------

# Convert boolean columns
df["Weekend"] = df["Weekend"].map({True: True, False: False, "TRUE": True, "FALSE": False})
df["Revenue"] = df["Revenue"].map({True: True, False: False, "TRUE": True, "FALSE": False})

# Convert categorical columns
categorical_cols = ["Month", "OperatingSystems", "Browser", "Region", "TrafficType", "VisitorType"]
for col in categorical_cols:
    df[col] = df[col].astype("category")

# Clip impossible values
duration_cols = ["Administrative_Duration", "Informational_Duration", "ProductRelated_Duration"]
for col in duration_cols:
    df[col] = df[col].clip(lower=0)

df["BounceRates"] = df["BounceRates"].clip(0, 1)
df["ExitRates"]   = df["ExitRates"].clip(0, 1)
df["SpecialDay"]  = df["SpecialDay"].clip(0, 1)

# ------------------------------------------------------------------
# 3. Check after cleaning
# ------------------------------------------------------------------
print("\nAfter cleaning:")
print(df.info())
print("\nRevenue distribution:")
print(df["Revenue"].value_counts(normalize=True).round(3))

# ------------------------------------------------------------------
# 4. Save the cleaned data
# ------------------------------------------------------------------
output_path = Path(__file__).resolve().parent.parent / "data" / "online_shoppers_cleaned.csv"
df.to_csv(output_path, index=False)
print(f"\nCleaned data saved to: {output_path}")




# ------------------------------------------------------------------
# 1. Load the cleaned data
# ------------------------------------------------------------------
data_path = Path(__file__).resolve().parent.parent / "data" / "online_shoppers_cleaned.csv"
df = pd.read_csv(data_path)

print("Original shape:", df.shape)
print("\nColumns before encoding:")
print(df.columns.tolist())

# ------------------------------------------------------------------
# 2. One-Hot Encoding
# ------------------------------------------------------------------
# Columns to encode
categorical_cols = [
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType"
]

# Perform one-hot encoding
# drop_first=True avoids the dummy variable trap (multicollinearity)
df_encoded = pd.get_dummies(
    df,
    columns=categorical_cols,
    drop_first=True,          # recommended for most models
    dtype=int                 # makes the new columns 0/1 integers instead of True/False
)

print("\nShape after one-hot encoding:", df_encoded.shape)
print("\nColumns after encoding:")
print(df_encoded.columns.tolist())

# ------------------------------------------------------------------
# 3. Quick check
# ------------------------------------------------------------------
print("\nFirst 5 rows of encoded data:")
print(df_encoded.head())

# ------------------------------------------------------------------
# 4. Save the encoded dataset
# ------------------------------------------------------------------
output_path = Path(__file__).resolve().parent.parent / "data" / "online_shoppers_encoded.csv"
df_encoded.to_csv(output_path, index=False)
print(f"\nEncoded data saved to: {output_path}")