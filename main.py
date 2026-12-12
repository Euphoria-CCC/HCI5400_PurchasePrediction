#--------------import lib------------------#
import pandas as pd
import joblib
import json   #read models' name and path

from pathlib import Path   #path management

from src.evaluate_models import evaluate_predictions
from src.evaluate_models import evaluate_baseline


results = []



#--------------set path------------------#
ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs"

#--------------read and save data into variables------------------#
X_test = pd.read_csv(OUTPUT / "X_test.csv")
y_test = pd.read_csv(OUTPUT / "y_test.csv")["Revenue"]

#below for check
# print(X_test.shape)
# print(y_test.shape)
# print(y_test.value_counts())

#--------------read Mae's json file for later loop------------------#
with open(OUTPUT / "model_metadata.json", "r") as file:   #close after reading-only
    metadata = json.load(file)      #transfer json into a dictionary for later loop

#--------------use for loop to process all models------------------#
for model_name, model_path in metadata["model_files"].items():

#--------------load models------------------#
    model = joblib.load(OUTPUT / model_path)

#--------------run a model------------------#
    model_prediction = model.predict(X_test)

    # below for check
    # print(model_prediction)
    # print(model_prediction.shape)

#--------------test a model and save the result into "results" for later output------------------#

    result = evaluate_predictions(y_test, model_prediction,model_name)  # notice here's result (of A model) not results (of ALL models)

    results.append(result)


#--------------test baseline(all false/0) and save------------------#
baseline_result = evaluate_baseline(y_test)
results.append(baseline_result)


#--------------transfer results into a DF for later saving------------------#
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1",       #use F1 instead of accuracy to sort since there's an imbalance of data; also align with Mae's choice in step2
    ascending=False
)

print(results_df)

#--------------save results into a csv------------------#
results_df.to_csv(
    OUTPUT / "test_evaluation_results.csv",
    index=False
)

