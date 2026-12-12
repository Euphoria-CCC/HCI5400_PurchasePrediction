
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier


# ------------------------------------------------------------------
# 1. Project configuration
# ------------------------------------------------------------------

RANDOM_STATE = 42
TEST_SIZE = 0.20

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "online_shoppers_cleaned.csv"

OUTPUT_DIR = PROJECT_ROOT / "outputs"


# ------------------------------------------------------------------
# 2. Load the cleaned dataset
# ------------------------------------------------------------------

def load_data():

    df = pd.read_csv(DATA_PATH)

    print("Dataset shape:", df.shape)
    print("\nMissing values:", df.isnull().sum().sum())

    print("\nRevenue distribution:")
    print(df["Revenue"].value_counts())

    return df


# ------------------------------------------------------------------
# 3. Separate features and target variable
# ------------------------------------------------------------------

def split_data(df):

    X = df.drop(columns=["Revenue"])

    y = df["Revenue"].astype(str).str.lower().map(
        {"true": 1, "false": 0, "1": 1, "0": 0}
    )

    if y.isna().any():
        raise ValueError("Revenue contains invalid or missing values.")

    y = y.astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("\nTraining set shape:", X_train.shape)
    print("Testing set shape:", X_test.shape)

    print("\nTraining target distribution:")
    print(y_train.value_counts(normalize=True).round(3))

    print("\nTesting target distribution:")
    print(y_test.value_counts(normalize=True).round(3))

    return X_train, X_test, y_train, y_test


# ------------------------------------------------------------------
# 4. Create preprocessing pipeline
# ------------------------------------------------------------------

def create_preprocessor(X_train):

    categorical_cols = [
        "Month",
        "OperatingSystems",
        "Browser",
        "Region",
        "TrafficType",
        "VisitorType"
    ]

    numerical_cols = [
        col for col in X_train.columns
        if col not in categorical_cols + ["Weekend"]
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                StandardScaler(),
                numerical_cols
            ),
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                ),
                categorical_cols
            ),
            (
                "boolean",
                "passthrough",
                ["Weekend"]
            )
        ]
    )

    return preprocessor


# ------------------------------------------------------------------
# 5. Define machine learning models
# ------------------------------------------------------------------

def get_models():

    models = {

        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE
        ),

        "Decision Tree": DecisionTreeClassifier(
            max_depth=10,
            random_state=RANDOM_STATE
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),

        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            random_state=RANDOM_STATE
        )
    }

    return models


# ------------------------------------------------------------------
# 6. Run the program
# ------------------------------------------------------------------

if __name__ == "__main__":

    df = load_data()

    X_train, X_test, y_train, y_test = split_data(df)

    preprocessor = create_preprocessor(X_train)

    models = get_models()

    print("\nAvailable models:")

    for name in models:
        print("-", name)
