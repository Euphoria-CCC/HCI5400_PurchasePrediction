# if it's Eliot reading, please ignore this
# if it's Adam or whoever else reading, please check our random seed
# nobody noticed the reference, so here we are :(

# just do not want to start coding at the very beginning

# include<stdio.h>
# int main() {
#     printf("Hello World\n");
#     return 0;
# }

# wait, wrong language
# writing in Python is against my personal beliefs
# anyway...

#--------------import needed libraries--------------------#

import matplotlib.pyplot as plt
import numpy as np     # not going to delete it, what if it becomes useful later?
from pathlib import Path

from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score
from sklearn.metrics import ConfusionMatrixDisplay



#--------------set a path for savings--------------------#

FIGURE_DIR = Path(__file__).resolve().parent.parent / "outputs" / "confusion_matrices"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)    #create the directory

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs" / "classification_reports"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


#--------------define function for later use--------------------#

def evaluate_predictions(model_true, model_prediction, model_name):

    print(f"\nModel: {model_name}\n")


# --------------accuracy--------------------#

    accuracy = accuracy_score(model_true, model_prediction)

    print(f"Accuracy: {accuracy:.2%}\n")     #use percentage

#--------------confusion matrix--------------------#

    matrix_conf = confusion_matrix(model_true, model_prediction, labels=[0, 1])

#    print(f"Confusion Matrix:\n{matrix_conf}\n")

#--------------classification report--------------------#

    report_class = classification_report(model_true, model_prediction, labels=[0, 1], zero_division=0, output_dict=True) # in case all predictions are fault; use dictionary for better look

    report_text = classification_report(model_true, model_prediction, labels=[0, 1], target_names=["Not Purchased", "Purchased"], zero_division=0)  #clarify the labels

#    print(f"Classification:\n{report_class}\n")

    with open(OUTPUT_DIR / f"{model_name}_report.txt", "w") as file:
        file.write(report_text)

#--------------draw confusion matrix--------------------#

    disp = ConfusionMatrixDisplay(confusion_matrix=matrix_conf, display_labels=["Not purchased", "Purchased"])   #label is for display, default is [False, True]

    disp.plot(cmap="Blues", values_format="d")

    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Trained Model's Prediction")
    plt.ylabel("Actual Data")

# To whoever read this: Remember, the MATRIX is everywhere, it is all around us.
# Fear the old Matrix.

    plt.tight_layout()

    plt.savefig(FIGURE_DIR / f"{model_name}.png",dpi=300)  #save figures

    plt.show()
    plt.close()     #close figures everytime

#--------------return results to main for output--------------------#

    return {
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": report_class["1"]["precision"],
        "Recall": report_class["1"]["recall"],
        "F1": report_class["1"]["f1-score"]
    }


#--------------baseline model--------------------#

def evaluate_baseline(model_true):

    baseline_prediction = [0] * len(model_true)

    return evaluate_predictions(model_true,baseline_prediction,"Baseline")



#--------------for test--------------------#

# if __name__ == "__main__":   #make sure only works when directly running this file
#
#     model_true = [0, 0, 0, 0, 0,
#            0, 0, 0, 1, 1]
#
#     model_prediction = [0, 0, 0, 0, 0,
#               0, 0, 1, 0, 1]
#
#     evaluate_predictions(model_true, model_prediction, "Test Model")
#
#     evaluate_baseline(model_true)
