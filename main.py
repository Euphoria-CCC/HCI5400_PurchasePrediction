# This is the file to organize the whole project
# I commented out the part to run files of data processing and model training in this file
# Since we've already run these sections


#--------------import lib------------------#

import pandas as pd    # im sad pandas does not mean pandas
import joblib   # to load the models
import json   #read models' name and path

from pathlib import Path   #path management

from src.evaluate_models import evaluate_predictions
from src.evaluate_models import evaluate_baseline
import matplotlib.pyplot as plt

import subprocess
import sys


results = []



#--------------set path------------------#

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs"

# #--------------run data processing and model training when needed------------------#

# subprocess.run(
#     [sys.executable, str(ROOT / "src" / "preprocessing.py")],  # use currently using interpreter to avoid potential error
#     check=True
# )
#
# subprocess.run(
#     [sys.executable, str(ROOT / "src" / "train_models.py")],  # same as above
#     check=True
# )


#--------------read and save data into variables------------------#

X_test = pd.read_csv(OUTPUT / "X_test.csv")
y_test = pd.read_csv(OUTPUT / "y_test.csv")["Revenue"]

# Below for check
# print(X_test.shape)
# print(y_test.shape)
# print(y_test.value_counts())

#--------------read teammate's json file for later loop------------------#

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

    # ive been thinking of how to write unmaintainable code...

#--------------test a model and save the result into "results" for later output------------------#

    result = evaluate_predictions(y_test, model_prediction,model_name)  # notice here's result (of A model) not results (of ALL models)

    results.append(result)


#--------------test baseline(all false/0) and save------------------#

baseline_result = evaluate_baseline(y_test)
results.append(baseline_result)


#--------------transfer results into a DF for later saving------------------#

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1",       #use F1 instead of accuracy to sort since there's an imbalance of data; also align with teammate's choice in step2
    ascending=False
)

print(f"\nResults report: \n\n{results_df.to_string(index=False)}")     #do not print index, ugly

#--------------save results into a csv------------------#

results_df.to_csv(
    OUTPUT / "test_evaluation_results.csv",
    index=False
)

#--------------draw a comparing figure (without judgment and prejudice)------------------#

results_df.plot(
    x="Model",
    y=["Accuracy", "Precision", "Recall", "F1"],
    kind="bar",
    figsize=(12, 6)
)

plt.title("Model Performance Comparison")
plt.xlabel("Model")
plt.ylabel("Score")
plt.xticks(rotation=0)

plt.legend(loc="lower center",bbox_to_anchor=(0.5, 1.1),ncol=4)  #place legend at the top, a legend deserves to be placed there

plt.tight_layout()
plt.savefig(OUTPUT / "model_comparison.png", dpi=300)

plt.show()

# "Finally, the nightmare has ended."(Gehrman, the first hunter, 2015)
# Hey, the comments won't impair our grades, will they?!

# All confusing comments are mine. My teammates are innocent ;A;    -definitely_not_jojo