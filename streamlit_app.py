"""Interactive holdout evaluation dashboard for Credit Wise."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st


st.set_page_config(page_title="Credit Wise", page_icon="📊", layout="centered")
st.title("Credit Wise")
st.caption("Loan approval classification · Model evaluation")

results = json.loads(Path(__file__).with_name("evaluation.json").read_text(encoding="utf-8"))
models = results["models"]

st.subheader("Compare classifiers")
st.bar_chart(pd.DataFrame(models).T[["accuracy", "precision", "recall", "f1"]], y_label="Score (0–1)")
name = st.selectbox("Inspect a model", list(models), index=list(models).index("Gradient boosting"))
selected = models[name]
for column, metric in zip(st.columns(4), ("accuracy", "precision", "recall", "f1")):
    column.metric(metric.upper() if metric == "f1" else metric.title(), f"{selected[metric]:.1%}")

st.subheader("Confusion matrix")
matrix = pd.DataFrame(
    selected["confusion_matrix"],
    index=["Actual not approved", "Actual approved"],
    columns=["Predicted not approved", "Predicted approved"],
)
st.dataframe(matrix, width="stretch")
st.caption("Rows show the observed label; columns show the model prediction.")

st.subheader("Evaluation method")
st.markdown(
    f"The source dataset had **{results['rows']:,} records**. "
    f"We excluded **{results['excluded_unlabeled_rows']}** records without approval labels and used "
    f"**{results['training_rows']}** for training and **{results['test_rows']}** for a stratified holdout. "
    "Imputation, scaling, and categorical encoding were fitted on the training set only."
)
st.info("Educational model comparison. This dashboard shows aggregate results and does not make lending decisions.")
