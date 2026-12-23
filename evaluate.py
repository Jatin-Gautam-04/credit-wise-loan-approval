"""Evaluate the four models from the Credit Wise notebook on labeled rows."""

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


def evaluate(data):
    labels = data["Loan_Approved"].astype("string").str.strip().str.lower().map({"no": 0, "yes": 1})
    labeled = labels.notna()
    features = data.loc[labeled].drop(columns=["Loan_Approved", "Applicant_ID"]).copy()
    for column in ("Credit_Score", "DTI_Ratio"):
        features[f"{column}_squared"] = features.pop(column).pow(2)

    train_x, test_x, train_y, test_y = train_test_split(
        features, labels[labeled].astype(int), test_size=0.2, random_state=42,
        stratify=labels[labeled],
    )
    preprocessing = ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer()), ("scale", StandardScaler())]),
         make_column_selector(dtype_include="number")),
        ("categorical", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                                   ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
         make_column_selector(dtype_exclude="number")),
    ])
    models = {
        "Logistic regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision tree": DecisionTreeClassifier(random_state=42),
        "Random forest": RandomForestClassifier(random_state=42),
        "Gradient boosting": GradientBoostingClassifier(random_state=42),
    }
    results = {}
    for name, model in models.items():
        pipeline = Pipeline([("preprocess", preprocessing), ("model", model)])
        predictions = pipeline.fit(train_x, train_y).predict(test_x)
        precision, recall, f1, _ = precision_recall_fscore_support(
            test_y, predictions, average="binary", zero_division=0,
        )
        results[name] = {
            "accuracy": accuracy_score(test_y, predictions),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "confusion_matrix": confusion_matrix(test_y, predictions, labels=[0, 1]).tolist(),
        }

    return {
        "rows": len(data), "excluded_unlabeled_rows": int((~labeled).sum()),
        "training_rows": len(train_y), "test_rows": len(test_y), "models": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Path to the local loan.csv")
    parser.add_argument("--out", type=Path, default=Path("evaluation.json"))
    args = parser.parse_args()
    args.out.write_text(json.dumps(evaluate(pd.read_csv(args.csv)), indent=2) + "\n", encoding="utf-8")
