# Credit Wise

Credit Wise compares four scikit-learn classifiers on a loan approval dataset. The Streamlit dashboard lets you compare holdout accuracy, precision, recall, and F1 score, then inspect each confusion matrix.

## Project files

- `credit_wise_Loan_project.ipynb` documents the original exploratory analysis and feature engineering.
- `evaluate.py` reproduces the revised evaluation using a local copy of `loan.csv`.
- `evaluation.json` contains aggregate metrics used by the dashboard.
- `streamlit_app.py` displays the metrics and confusion matrices.

## Evaluation

The revised run excludes missing approval labels rather than filling in the target. It uses a stratified 80/20 split, squares credit score and debt-to-income ratio, and fits preprocessing only on the training data. The four models are logistic regression, decision tree, random forest, and gradient boosting. The notebook's exploratory scores and the dashboard's revised scores are from different evaluation procedures.

## Run the dashboard

```powershell
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

To reproduce the evaluation with a local copy of the dataset:

```powershell
python -m pip install -r requirements-evaluation.txt
python evaluate.py path/to/loan.csv
```

The dataset and saved model files stay local. The public dashboard uses aggregate results and is for educational model comparison.
