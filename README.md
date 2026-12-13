# Preface

This file is actually a before-guidance for my teammates, but feel free to read if you'd like

But I suggest reading section 2, 4 and 5 though maybe only section 2 is truly helpful (for review)

There may be some minor differences since I created some new directories to save the results

Enjoy!


# HCI5400_PurchasePrediction

# 1. Before You Start

## PyCharm

Since we used PhpStorm for Project 1, you can import your previous JetBrains settings when setting up PyCharm if prompted.

You may need to log into your GitHub account again in PyCharm:

Settings → Version Control → GitHub

Then clone this repository as we did for Project 1.

## Python Interpreter

Unlike our previous project, this one requires a Python environment.

Go to:

Settings → Python → Interpreter

If you don't have an interpreter configured:

Click Add Interpreter → Add Local Interpreter.

Create a new Virtualenv environment.

Select Python 3.12 as the base interpreter (recommended).

Keep the environment in the .venv folder inside the project.

If Python is not installed on your computer, you may need to download it first:

https://www.python.org/downloads/

## Installing Libraries

I've included a requirements.txt file with the libraries we will probably need for this project.

Open the Terminal in PyCharm and run:

python -m pip install -r requirements.txt

Make sure you are using the project's Python environment. You should normally see (.venv) at the beginning of your terminal.

If you are using Windows and the command doesn't work, try:

.\.venv\Scripts\python.exe -m pip install -r requirements.txt

You might see a lot more libraries installed than those listed in requirements.txt. This is normal since some libraries depend on others.

You can check the installed libraries under Python Interpreter in Settings.

To make sure everything works, run:

python -c "import numpy, pandas, matplotlib, seaborn, sklearn, streamlit, joblib; print('All imports successful!')"

# 2. File Structure

```
HCI5400_PurchasePrediction/
├── data/
│   └── online_shoppers_intention.csv
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── train_models.py
│   └── evaluate_models.py
├── outputs/
├── main.py
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

data/ — I've already included the original dataset, so you don't need to download it separately.

src/ — Where we will write most of our Python code.

__init__.py — Allows us to organize and import Python modules from src. Just leave it empty for now.

preprocessing.py — Data exploration, cleaning, preprocessing, and initial visualizations.

train_models.py — Training/testing split, model training, and cross-validation.

evaluate_models.py — Model evaluation, performance comparison, and visualizations.

main.py — Where we will eventually connect everything and run the entire project.

app.py — Optional interactive interface for extra credit.

outputs/ — Where we can save generated figures, results, and trained models. This folder can be created when needed.

requirements.txt — Lists the libraries needed for the project. Please update it if you introduce a new library.

.gitignore — Prevents personal IDE settings, virtual environments, and other unnecessary files from being uploaded to GitHub. I've already configured it.

# 3. A Few Things to Keep in Mind

Please work on your own branch since we are working in different parts this time. It should be easier to merge 3 branches.

Try to keep your code in the corresponding Python file.

Don't modify the original CSV file directly.

Avoid using absolute file paths since we all have different local directories.

We should agree on the features, training/testing split, and function interfaces so our code can work together.

For now, I suggest an 80/20 stratified training/testing split with random_state=42.

Any scaling or other preprocessing that learns from the data should be fitted on the training data only.

Please keep track of any external resources or AI tools you use, since we need to mention them in our final writeup.

Feel free to update this README if anything changes or if you find something that might help the rest of us.

# 4. An Unanswered Research Question

I'm wondering how many people will actually read the README.

Usually I do not, maybe it's a bad habit.

# 5. GenAI-used Disclosure

I wrote the notices in my own words and asked ChatGPT to summary them into the paragraphs above except section 4.

Not really good at writing long documents, sorry, I should practice more.

Actually I also forgot to type the periods...

Other parts is 

# Dataset

UCI Online Shoppers Purchasing Intention Dataset

https://archive.ics.uci.edu/dataset/468/online

12,330 shopping sessions, 17 features, and Revenue as the target variable (True = Purchase, False = No Purchase).

Dataset citation: Sakar, C., & Kastro, Y. (2018). Online Shoppers Purchasing Intention Dataset. UCI Machine Learning Repository. https://doi.org/10.24432/C5F88Q

License: CC BY 4.0