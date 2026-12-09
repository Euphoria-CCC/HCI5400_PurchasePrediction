import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sb
from pandas.plotting import scatter_matrix

# Ignore filter type warnings
import warnings
warnings.filterwarnings('ignore')

# Loading dataset
data_path = Path(__file__).resolve().parent.parent / "data" / "online_shoppers_intention.csv"
df = pd.read_csv(data_path)
print(df.head())


# Explore the type of data present in each of the columns present in the dataset
print(df.info())

# Statistical Summary of the Dataset
print(df.describe())

# Check the number of null values in the dataset columns wise, if any
print(df.isnull().sum())


# Boxplots (better layout)
numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
plt.figure(figsize=(15, 10))
df[numeric_cols].plot(kind="box", subplots=True, layout=(4, 4), sharex=False, sharey=False, figsize=(15, 12))
plt.suptitle("Boxplots of Numerical Features", fontsize=16)
plt.tight_layout()
plt.show()


# Heat map to investigate correlations between dataset factors

# Compute correlation matrix (numeric columns only)
co_mtx = df.corr(numeric_only=True)

# Create a larger figure
plt.figure(figsize=(12, 10))

# Draw the heatmap
sb.heatmap(
    co_mtx,
    annot=True,              # Show correlation values
    fmt=".2f",               # Round to 2 decimal places
    cmap="coolwarm",         # Better diverging colormap (red = positive, blue = negative)
    center=0,                # Center the colormap at 0
    square=True,             # Make cells square
    linewidths=0.5,          # Thin lines between cells
    cbar_kws={"shrink": 0.8} # Slightly smaller color bar
)

plt.title("Correlation Heatmap of Numerical Features", fontsize=16, pad=20)
plt.xticks(rotation=45, ha="right")   # Rotate x labels for readability
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()


# Scatter plots of each pair of attributes

# First get only the numeric columns
numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
numeric_df = df[numeric_cols]

# Now create the scatter matrix
pd.plotting.scatter_matrix(numeric_df, figsize=(15, 15), diagonal="hist")
plt.show()