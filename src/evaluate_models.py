# import needed libraries

import matplotlib.pyplot as plt
import numpy as np

from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score
from sklearn.metrics import ConfusionMatrixDisplay


#--------------define function for later use--------------------#
def evaluate_predictions(model_true, model_prediction, model_name):

    print(f"\nModel: {model_name}\n")


# --------------accuracy--------------------#

    accuracy = accuracy_score(model_true, model_prediction)

    print(accuracy)

#--------------confusion matrix--------------------#

    matrix_conf = confusion_matrix(model_true, model_prediction, labels=[False, True])

    print(matrix_conf)

#--------------classification report--------------------#

    report_class = classification_report(model_true, model_prediction, labels=[False, True], zero_division=0) # in case all predictions are fault

    print(report_class)

#--------------draw confusion matrix--------------------#

    disp = ConfusionMatrixDisplay(confusion_matrix=matrix_conf, display_labels=["Not purchased", "Purchased"])   #label is for display, default is [False, True]

    disp.plot(cmap="Blues", values_format="d")

    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Trained Model's Prediction")
    plt.ylabel("Actual Data")


    plt.tight_layout()

    plt.show()



#--------------baseline model--------------------#
def evaluate_baseline(model_true):

    baseline_prediction = [False] * len(model_true)

    evaluate_predictions(model_true,baseline_prediction,"Baseline")

#--------------for test--------------------#

if __name__ == "__main__":   #make sure only works when directly running this file

    model_true = [False, False, False, False, False,
           False, False, False, True, True]

    model_prediction = [False, False, False, False, False,
              False, False, True, False, True]

    evaluate_predictions(model_true, model_prediction, "Test Model")

    evaluate_baseline(model_true)
