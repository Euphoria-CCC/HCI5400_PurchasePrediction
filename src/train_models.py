
import pandas as pd
import joblib
import json
from pathlib import Path

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate
)

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from sklearn.metrics import make_scorer
from sklearn.metrics import precision_score, recall_score, f1_score


# ------------------------------------------------------------------
# 1. Project configuration
# ------------------------------------------------------------------

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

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
        ),

        "K-Nearest Neighbors": KNeighborsClassifier(
            n_neighbors=5
        ),

        "Support Vector Machine": SVC(
            kernel="rbf",
            probability=True,
            random_state=RANDOM_STATE
        )
    }

    return models


# ------------------------------------------------------------------
# 6. Train models using stratified cross-validation
# ------------------------------------------------------------------

def train_models(X_train, y_train, preprocessor, models):

    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(
            precision_score, zero_division=0
        ),
        "recall": make_scorer(
            recall_score, zero_division=0
        ),
        "f1": make_scorer(
            f1_score, zero_division=0
        ),
        "roc_auc": "roc_auc"
    }

    results = []

    trained_models = {}

    for name, model in models.items():

        print("\n" + "=" * 60)
        print(f"Training: {name}", flush=True)
        print("=" * 60)

        pipeline = Pipeline(
            steps=[
                ("preprocessor", clone(preprocessor)),
                ("classifier", clone(model))
            ]
        )

        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            error_score="raise"
        )

        model_results = {
            "Model": name,
            "Accuracy": scores["test_accuracy"].mean(),
            "Precision": scores["test_precision"].mean(),
            "Recall": scores["test_recall"].mean(),
            "F1": scores["test_f1"].mean(),
            "F1 Std": scores["test_f1"].std(),
            "ROC-AUC": scores["test_roc_auc"].mean(),
            "Fit Time (s)": scores["fit_time"].mean()
        }

        results.append(model_results)

        print(
            f"Accuracy:  {model_results['Accuracy']:.4f}"
        )

        print(
            f"Precision: {model_results['Precision']:.4f}"
        )

        print(
            f"Recall:    {model_results['Recall']:.4f}"
        )

        print(
            f"F1 Score:  {model_results['F1']:.4f}"
        )

        print(
            f"ROC-AUC:   {model_results['ROC-AUC']:.4f}"
        )

        # Fit final pipeline on the entire training dataset
        pipeline.fit(X_train, y_train)

        trained_models[name] = pipeline

        print(f"{name} training completed.", flush=True)

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="F1",
        ascending=False
    ).reset_index(drop=True)

    return results_df, trained_models



# ------------------------------------------------------------------
# 7. Save trained models and results
# ------------------------------------------------------------------

def save_outputs(results_df, trained_models, X_test, y_test):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    models_dir = OUTPUT_DIR / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    # Save cross-validation results
    results_df.to_csv(
        OUTPUT_DIR / "cross_validation_results.csv",
        index=False
    )

    # Save each trained model pipeline
    model_files = {}

    for name, model in trained_models.items():

        filename = name.lower().replace("-", "_").replace(" ", "_")
        filename += ".joblib"

        model_path = models_dir / filename

        joblib.dump(model, model_path)

        model_files[name] = f"models/{filename}"

        print(f"Saved model: {filename}")

    # Identify and save the best model
    best_model_name = results_df.iloc[0]["Model"]

    joblib.dump(
        trained_models[best_model_name],
        OUTPUT_DIR / "best_model.joblib"
    )

    # Save held-out testing data
    X_test.to_csv(
        OUTPUT_DIR / "X_test.csv",
        index=False
    )

    y_test.to_csv(
        OUTPUT_DIR / "y_test.csv",
        index=False
    )

    # Save project configuration and metadata
    metadata = {
        "target_column": "Revenue",
        "target_mapping": {
            "False": 0,
            "True": 1
        },
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "cv_folds": CV_FOLDS,
        "selection_metric": "F1",
        "best_model": best_model_name,
        "best_cv_f1": float(results_df.iloc[0]["F1"]),
        "test_samples": len(X_test),
        "features": X_test.columns.tolist(),
        "model_files": model_files
    }

    with open(OUTPUT_DIR / "model_metadata.json", "w") as file:
        json.dump(metadata, file, indent=4)

    print("\nAll outputs saved successfully.")
    print(f"Output directory: {OUTPUT_DIR}")


# ------------------------------------------------------------------
# 8. Run the program
# ------------------------------------------------------------------

if __name__ == "__main__":

    df = load_data()

    X_train, X_test, y_train, y_test = split_data(df)

    preprocessor = create_preprocessor(X_train)

    models = get_models()

    print("\nAvailable models:")

    for name in models:
        print("-", name)

    results_df, trained_models = train_models(
        X_train,
        y_train,
        preprocessor,
        models
    )

    print("\n" + "=" * 60)
    print("CROSS-VALIDATION RESULTS")
    print("=" * 60)

    print(
        results_df.round(4).to_string(index=False)
    )

    print("\nBest model based on mean F1 score:")
    print(results_df.iloc[0]["Model"])

    save_outputs(
        results_df,
        trained_models,
        X_test,
        y_test
    )
