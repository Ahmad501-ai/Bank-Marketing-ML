"""Read the saved evaluation reports without running inference or training."""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
METRICS = ["F1", "Precision", "Recall", "Accuracy", "ROC-AUC"]

st.set_page_config(page_title="Bank Marketing | Model performance", layout="wide")
st.markdown(":blue[**BANK MARKETING**]  /  Evaluation")
st.title("Model performance")
test, validation = st.tabs(["Final test", "Validation comparison"])

with test:
    report = json.loads((REPORTS / "final_test_evaluation.json").read_text(encoding="utf-8"))
    st.subheader(report["final_model"])
    st.caption(f"{report['test_records']} held-out records  ·  "
               f"Decision threshold {report['decision_threshold']:.2f}  ·  "
               "Evaluated after model selection")
    for col, name in zip(st.columns(len(METRICS)), METRICS):
        col.metric(name, f"{report['test_metrics'][name]:.2%}")
    counts = report["confusion_matrix"]
    st.info(f"The model detected {counts['TP']} of {counts['TP'] + counts['FN']} subscribers. "
            f"It missed {counts['FN']} subscribers and flagged {counts['FP']} non-subscribers.")
    matrix, roc = st.columns(2)
    matrix.image(str(REPORTS / "final_test_confusion_matrix.png"),
                 caption="Classification counts at the selected threshold")
    roc.image(str(REPORTS / "final_test_roc_curve.png"),
              caption="True positive rate versus false positive rate across thresholds")

with validation:
    st.subheader("Five tuned classifiers")
    st.caption("Experiment 3 · Same validation split for all five models, before threshold "
               "optimization. The final model also considered stability and robustness.")
    scores = pd.read_csv(ROOT / "reproduced" / "experiment_03_hyperparameter_tuning.csv")
    metric = st.selectbox("Rank by", METRICS)
    ranked = scores[["Model", *METRICS]].sort_values(metric, ascending=False)
    st.vega_lite_chart(ranked, {
        "height": 210,
        "mark": {"type": "bar", "color": "#237B85", "cornerRadiusEnd": 4},
        "encoding": {
            "y": {"field": "Model", "type": "nominal", "sort": "-x", "title": None},
            "x": {"field": metric, "type": "quantitative", "scale": {"domain": [0, 1]}},
            "tooltip": [{"field": "Model", "type": "nominal"},
                        {"field": metric, "type": "quantitative", "format": ".4f"}],
        },
    }, use_container_width=True)
    st.dataframe(ranked, hide_index=True, column_config={
        name: st.column_config.NumberColumn(format="%.4f") for name in METRICS
    })
    st.caption("Scores range from 0 to 1. F1 balances precision and recall when subscriptions are rare.")
    st.download_button("Download validation scores", ranked.to_csv(index=False),
                       "validation_scores.csv", "text/csv")
