
# Model Training Report

## 1. Overview

The objective of this phase was to train and compare multiple machine learning classification models to predict whether an online shopping session would result in a purchase.

Six classification algorithms were implemented and compared using stratified five-fold cross-validation. The best-performing model was selected based on its mean F1 score and exported for subsequent evaluation and integration into the application.

## 2. Dataset and Target Variable

The cleaned Online Shoppers Purchasing Intention dataset was used for model training.

- Total observations: 12,330
- Number of input features: 17
- Missing values: 0
- Target variable: Revenue
- Negative class (no purchase): 10,422 observations (84.5%)
- Positive class (purchase): 1,908 observations (15.5%)

The binary target variable was encoded as follows:

- False = 0 (no purchase)
- True = 1 (purchase)

The dataset exhibits class imbalance, with substantially more non-purchasing sessions than purchasing sessions. This imbalance was considered when selecting the evaluation metrics and training methodology.

## 3. Training and Testing Split

The dataset was divided into training and testing subsets using an 80/20 stratified split.

| Dataset | Samples | Features | Percentage |
|---|---:|---:|---:|
| Training set | 9,864 | 17 | 80% |
| Testing set | 2,466 | 17 | 20% |

A random state of 42 was used to ensure reproducibility.

Stratification preserved the original class distribution across both subsets, ensuring that purchasing and non-purchasing sessions were proportionally represented.

The testing subset was reserved for the subsequent model evaluation phase and was not used for model selection or training.

## 4. Feature Preprocessing

A preprocessing pipeline was implemented using scikit-learn to ensure consistent feature transformation during training, validation, and prediction.

### 4.1 Numerical Features

The following numerical features were standardized using StandardScaler:

- Administrative
- Administrative_Duration
- Informational
- Informational_Duration
- ProductRelated
- ProductRelated_Duration
- BounceRates
- ExitRates
- PageValues
- SpecialDay

Standardization reduces differences in feature scales and is particularly beneficial for scale-sensitive algorithms such as Logistic Regression, K-Nearest Neighbors, and Support Vector Machine.

### 4.2 Categorical Features

The following categorical features were transformed using OneHotEncoder:

- Month
- OperatingSystems
- Browser
- Region
- TrafficType
- VisitorType

One-hot encoding allows categorical variables to be represented numerically without introducing artificial ordinal relationships.

### 4.3 Binary Feature

The Weekend feature was passed through the preprocessing pipeline without additional scaling or one-hot encoding.

### 4.4 Data Leakage Prevention

Preprocessing and classification were combined within scikit-learn pipelines.

During cross-validation, preprocessing transformations were fitted exclusively on the training portion of each fold. The fitted transformations were subsequently applied to the corresponding validation portion.

This approach prevents information from validation or testing data from influencing the training process and supports a more reliable estimate of model generalization.

## 5. Machine Learning Models

Six supervised classification algorithms were implemented.

### 5.1 Logistic Regression

Logistic Regression was included as a linear classification baseline. It provides a relatively interpretable and computationally efficient approach to binary classification.

### 5.2 Decision Tree

The Decision Tree classifier captures nonlinear relationships by recursively partitioning the feature space according to decision rules.

### 5.3 Random Forest

Random Forest combines multiple decision trees to improve predictive performance and reduce the instability associated with individual decision trees.

### 5.4 Gradient Boosting

Gradient Boosting sequentially constructs an ensemble of weak learners, with each successive learner attempting to improve upon the errors of the previous ensemble.

### 5.5 K-Nearest Neighbors

K-Nearest Neighbors classifies observations based on the classes of nearby observations in the feature space.

### 5.6 Support Vector Machine

Support Vector Machine identifies decision boundaries that separate classes by maximizing the margin between observations belonging to different classes.

The inclusion of linear, tree-based, ensemble, distance-based, and margin-based algorithms enabled a broad comparison of different classification approaches.

### 5.7 Model Hyperparameters

| Model | Hyperparameter Configuration |
|---|---|
| Logistic Regression | max_iter=1000 |
| Decision Tree | max_depth=10 |
| Random Forest | n_estimators=100, n_jobs=-1 |
| Gradient Boosting | n_estimators=100, learning_rate=0.1 |
| K-Nearest Neighbors | n_neighbors=5 |
| Support Vector Machine | kernel="rbf", probability=True |

A random state of 42 was specified for models that support random state configuration. The models were compared using the specified configurations without systematic hyperparameter optimization.

## 6. Cross-Validation Methodology

Stratified five-fold cross-validation was performed exclusively on the training dataset.

The training dataset was divided into five folds while preserving the original class distribution. Each model was trained on four folds and validated on the remaining fold. This process was repeated until every fold had served as the validation subset.

The following performance metrics were recorded:

- Accuracy: Proportion of correctly classified observations.
- Precision: Proportion of predicted purchasing sessions that were actual purchasing sessions.
- Recall: Proportion of actual purchasing sessions correctly identified by the model.
- F1 score: Harmonic mean of precision and recall.
- ROC-AUC: Ability of the model to distinguish between the positive and negative classes across classification thresholds.
- F1 standard deviation: Variation in F1 scores across validation folds.

Mean F1 score was selected as the primary model selection metric because the dataset contains a substantially smaller proportion of purchasing sessions.

Accuracy alone could provide a misleading representation of performance because a classifier that predicts all sessions as non-purchasing would achieve approximately 84.5% accuracy while failing to identify any purchasing sessions.

## 7. Cross-Validation Results

The following table presents the mean cross-validation performance of the six models, ranked by mean F1 score.

| Model | Accuracy | Precision | Recall | F1 | F1 SD | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Gradient Boosting | 0.9018 | 0.7145 | 0.6094 | 0.6576 | 0.0221 | 0.9318 |
| Random Forest | 0.8998 | 0.7597 | 0.5151 | 0.6138 | 0.0254 | 0.9235 |
| Decision Tree | 0.8847 | 0.6439 | 0.5727 | 0.6059 | 0.0075 | 0.8098 |
| Support Vector Machine | 0.8955 | 0.7430 | 0.4961 | 0.5946 | 0.0258 | 0.8816 |
| Logistic Regression | 0.8854 | 0.7469 | 0.3925 | 0.5141 | 0.0271 | 0.8944 |
| K-Nearest Neighbors | 0.8725 | 0.6525 | 0.3781 | 0.4781 | 0.0157 | 0.7998 |

Mean model fitting time was also recorded across the five cross-validation folds. K-Nearest Neighbors had the shortest mean fitting time (0.0084 seconds), while Support Vector Machine required the longest (3.8849 seconds). Gradient Boosting achieved the highest mean F1 score with a mean fitting time of 1.1795 seconds. These measurements are specific to the development environment and should not be interpreted as prediction latency.

These results represent cross-validation performance on the training dataset rather than final performance on the held-out testing dataset.

## 8. Results and Model Selection

Gradient Boosting achieved the highest mean F1 score of 0.6576 and was selected as the best-performing model.

It also achieved the highest mean accuracy, recall, and ROC-AUC among the six evaluated algorithms.

The model achieved:

- Accuracy: 90.18%
- Precision: 71.45%
- Recall: 60.94%
- F1 score: 65.76%
- ROC-AUC: 93.18%
- F1 standard deviation: 0.0221

Random Forest achieved the highest precision of 75.97%. However, its lower recall and F1 score indicate that it identified fewer actual purchasing sessions than Gradient Boosting.

Decision Tree demonstrated the lowest F1 standard deviation across validation folds, suggesting relatively consistent validation performance. Nevertheless, its overall mean F1 score was lower than that of Gradient Boosting.

Logistic Regression and K-Nearest Neighbors demonstrated comparatively low recall, indicating limitations in identifying purchasing sessions under the evaluated configurations.

Overall, Gradient Boosting provided the strongest observed balance between precision and recall while demonstrating strong discrimination between purchasing and non-purchasing sessions.

## 9. Model Export and Saved Outputs

Following cross-validation, all six models were fitted on the complete training subset and exported using joblib.

The exported models contain both the preprocessing pipeline and the trained classifier, allowing feature transformations and predictions to be performed consistently.

### Individual Model Files

The following files are stored in the outputs/models/ directory:

- logistic_regression.joblib
- decision_tree.joblib
- random_forest.joblib
- gradient_boosting.joblib
- k_nearest_neighbors.joblib
- support_vector_machine.joblib

### Additional Output Files

| File | Description |
|---|---|
| outputs/best_model.joblib | Selected Gradient Boosting pipeline |
| outputs/cross_validation_results.csv | Cross-validation performance metrics |
| outputs/model_metadata.json | Model configuration and feature information |
| outputs/X_test.csv | Reserved testing features |
| outputs/y_test.csv | Corresponding testing labels |

The metadata file records the selected model, target mapping, random state, cross-validation configuration, feature names, and paths to the exported models.

## 10. Model Functionality Verification

All six exported models were successfully reloaded using joblib.

Functionality checks confirmed that the saved models could:

- Load successfully without serialization errors.
- Accept the reserved testing features.
- Generate binary class predictions.
- Generate class probability estimates through predict_proba.
- Return probability arrays with the expected dimensions.

The selected best_model.joblib file was also successfully reloaded and used to generate predictions.

These checks verified model functionality and compatibility. They did not calculate or report held-out testing performance.

## 11. Reproducibility

The model training implementation is located in:

    src/train_models.py

The training process can be reproduced by running the following command from the project root directory after installing the required dependencies and completing data preprocessing:

    python src/train_models.py

Reproducibility is supported by:

- A fixed random state of 42.
- A consistent stratified 80/20 data split.
- Stratified five-fold cross-validation.
- Integrated preprocessing and classification pipelines.
- Saved model configuration and feature metadata.

Development and functionality testing were conducted using Python 3.9.6 and scikit-learn 1.6.1.

## 12. Handoff for Model Evaluation and Integration

The exported models and reserved testing data support the remaining project phases.

### Model Evaluation

The reserved X_test.csv and y_test.csv files can be used to independently assess the trained models on previously unseen observations.

Final evaluation may include confusion matrices, classification reports, ROC curves, and comparisons of held-out performance metrics.

### Application Integration

The best_model.joblib file can be loaded directly into the application.

The application should provide the 17 original input features using the feature names documented in model_metadata.json.

Because preprocessing is included in the exported pipeline, external standardization and one-hot encoding are not required before making predictions.

The model supports both binary purchase predictions and purchase probability estimates.

## 13. Limitations and Future Improvements
- Assessment of feature availability at prediction time, particularly PageValues, to identify potential information leakage in a real-world deployment.
Although Gradient Boosting achieved the highest cross-validation performance, its mean recall indicates that a proportion of actual purchasing sessions remained unidentified.

Potential future improvements include:

- Systematic hyperparameter optimization.
- Investigation of class imbalance mitigation techniques.
- Classification threshold optimization.
- Feature importance and model interpretability analysis.
- Evaluation using additional independent datasets.

Any model optimization should be conducted without using the reserved testing data for model selection.

## 14. Conclusion

Six machine learning classification models were successfully trained, compared, exported, and verified for functionality.

Gradient Boosting demonstrated the strongest overall cross-validation performance, achieving a mean F1 score of 0.6576 and a mean ROC-AUC of 0.9318.

The implementation provides a reproducible model training workflow that addresses class imbalance through stratified sampling and appropriate model selection metrics while preventing preprocessing-related data leakage.

The exported pipelines, performance results, metadata, and reserved testing datasets provide the necessary foundation for independent model evaluation and application integration.
