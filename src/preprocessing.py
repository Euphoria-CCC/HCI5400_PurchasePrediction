import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import seaborn as sb
import warnings
warnings.filterwarnings('ignore')

# Load the original data, accounting for the file path

data_path = Path(__file__).resolve().parent.parent / "data" / "online_shoppers_intention.csv"
df = pd.read_csv(data_path)

# Explore the type of data present in each of the columns present in the dataset
print(df.info())

# Statistical Summary of the Dataset
print(df.describe())

# Check the number of null values in the dataset columns wise, if any
print(df.isnull().sum())

# Cleaning the data

# ------------------------------------------------------------------
# Data Cleaning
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
# Check after cleaning
# ------------------------------------------------------------------
print("\nAfter cleaning:")
print(df.info())
print("\nRevenue distribution:")
print(df["Revenue"].value_counts(normalize=True).round(3))


# ------------------------------------------------------------------
# 3. Exploratory Data Analysis
# ------------------------------------------------------------------

# Select only numeric columns
numeric_df = df.select_dtypes(include=["int64", "float64"])

# Path to save the graphs to the outputs folder
output_dir = Path(__file__).resolve().parent.parent / "outputs"
output_dir.mkdir(exist_ok=True)

# 3.1 Histograms
numeric_df.hist(bins=20, figsize=(15, 12))
plt.suptitle("Histograms of Numerical Features", fontsize=16)
plt.tight_layout()
plt.savefig(output_dir / "01_histograms.png", dpi=300, bbox_inches="tight")
plt.show()

# 3.2 Boxplots
numeric_df.plot(kind="box", subplots=True, layout=(4, 4),
                sharex=False, sharey=False, figsize=(15, 12))
plt.suptitle("Boxplots of Numerical Features", fontsize=16)
plt.tight_layout()
plt.savefig(output_dir / "02_boxplots.png", dpi=300, bbox_inches="tight")
plt.show()

# 3.3 Scatter Matrix
pd.plotting.scatter_matrix(numeric_df, figsize=(15, 15), diagonal="hist")
plt.suptitle("Scatter Matrix of Numerical Features", fontsize=16)
plt.tight_layout()
plt.savefig(output_dir / "03_scatter_matrix.png", dpi=300, bbox_inches="tight")
plt.show()

# 3.4 Correlation Heatmap
co_mtx = df.corr(numeric_only=True)

plt.figure(figsize=(12, 10))
sb.heatmap(
    co_mtx,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    square=True,
    linewidths=0.5
)
plt.title("Correlation Heatmap of Numerical Features", fontsize=16, pad=20)
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(output_dir / "04_correlation_heatmap.png", dpi=300, bbox_inches="tight")
plt.show()

# ------------------------------------------------------------------
# 4. Save cleaned data
# ------------------------------------------------------------------
output_path = Path(__file__).resolve().parent.parent / "data" / "online_shoppers_cleaned.csv"
df.to_csv(output_path, index=False)
print(f"\nCleaned data saved to: {output_path}")



#Encoding the cleaned data

# ------------------------------------------------------------------
# Load the cleaned data
# ------------------------------------------------------------------
data_path = Path(__file__).resolve().parent.parent / "data" / "online_shoppers_cleaned.csv"
df = pd.read_csv(data_path)

print("Original shape:", df.shape)
print("\nColumns before encoding:")
print(df.columns.tolist())

# ------------------------------------------------------------------
# One-Hot Encoding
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
# Quick check
# ------------------------------------------------------------------
print("\nFirst 5 rows of encoded data:")
print(df_encoded.head())

# ------------------------------------------------------------------
# Save the encoded dataset
# ------------------------------------------------------------------
output_path = Path(__file__).resolve().parent.parent / "data" / "online_shoppers_encoded.csv"
df_encoded.to_csv(output_path, index=False)
print(f"\nEncoded data saved to: {output_path}")