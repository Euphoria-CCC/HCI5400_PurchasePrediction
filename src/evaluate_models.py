# import needed libraries

import matplotlib.pyplot as plt
import numpy as np

from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score
from sklearn.metrics import ConfusionMatrixDisplay


#--------------define function for later use--------------------#
def evaluate_predictions(model_true, model_prediction, model_name):




#--------------for test--------------------#
#need to be replaced later with step2 results

# model_true = [False, False, False, False, False, False, False, False, True, True]  #real data
#
# model_prediction = [False, False, False, False, False, False, False, True, False, True]  #predicted data

# --------------accuracy--------------------#

    accuracy = accuracy_score(model_true, model_prediction)

    print(accuracy)

#--------------confusion matrix--------------------#

    matrix_conf = confusion_matrix(model_true, model_prediction, labels=[False, True])

    print(matrix_conf)

#--------------classification report--------------------#

    report_class = classification_report(model_true, model_prediction)

    print(report_class)

#--------------draw confusion matrix--------------------#

    disp = ConfusionMatrixDisplay(confusion_matrix=matrix_conf, display_labels=["Not purchased", "Purchased"])   #label is for display, default is [False, True]

    disp.plot(cmap="Blues", values_format="d")

    plt.title("Confusion Matrix")
    plt.xlabel("Trained Model's Prediction")
    plt.ylabel("Actual Data")


    plt.tight_layout()

    plt.show()


#--------------make sure function only works when used or run in this file--------------------#

if __name__ == "__main__":

    model_true = [False, False, False, False, False,
           False, False, False, True, True]

    model_prediction = [False, False, False, False, False,
              False, False, True, False, True]

    evaluate_predictions(model_true, model_prediction, "Test Model")
