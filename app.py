"""Run with python -m streamlit run app.py."""
import json
from pathlib import Path

import streamlit as st

from prediction import GROUPS, INTEGER, LABELS, predict_customer, schema
from preprocessing import NUMERIC

st.set_page_config(page_title="Bank Marketing | Subscription preview", page_icon="🏦", layout="wide")
spec = schema()
defaults = {**spec["numeric_defaults"], **spec["categorical_defaults"]}
examples = json.loads(Path(__file__).with_name("demo_examples.json").read_text(encoding="utf-8"))


def clear_result():
    st.session_state.pop("result", None)
    st.session_state.pop("error", None)


def load_profile(profile):
    clear_result()
    for field, value in profile.items():
        st.session_state[field] = int(value) if field in INTEGER else value


def field_input(name):
    options = dict(key=name, on_change=clear_result)
    if name == "pdays":
        lo, hi = spec["numeric_ranges"][name]
        return st.selectbox(
            "Days since prior contact", [999, *range(int(lo), int(hi) + 1)],
            format_func=lambda v: "Not recorded" if v == 999 else str(v), **options
        )
    if name in NUMERIC:
        lo, hi = spec["numeric_ranges"][name]
        if name in INTEGER:
            return st.number_input(LABELS[name], int(lo), int(hi), step=1, **options)
        return st.number_input(LABELS[name], float(lo), float(hi), step=0.001,
                               format="%.3f", **options)
    return st.selectbox(LABELS[name], spec["categorical_options"][name],
                        format_func=lambda s: s.replace(".", " ").strip().capitalize(), **options)


if "age" not in st.session_state:
    load_profile(defaults)

st.markdown(":blue[**BANK MARKETING**]  /  Academic prototype")
st.title("Term deposit subscription")
st.write("Explore how a hypothetical customer profile changes the model’s prediction before a call.")
editor, panel = st.columns([2, 1], gap="large")
with editor:
    values = {}
    for index, (title, fields) in enumerate(GROUPS, start=1):
        with st.container(border=True):
            st.markdown(f"**:blue[0{index}]　{title}**")
            columns = st.columns(3)
            for i, name in enumerate(fields):
                with columns[i % 3]:
                    values[name] = field_input(name)

with panel:
    with st.container(border=True):
        st.subheader("Try a profile")
        st.caption("Load a sample, then edit any field or predict directly.")
        for example, label in zip(examples, ["No prior contact", "Prior campaign success"]):
            st.button(label, on_click=load_profile, args=(example["inputs"],), use_container_width=True)
        st.button("Reset to defaults", on_click=load_profile, args=(defaults,), use_container_width=True)
    with st.container(border=True):
        st.subheader("Prediction")
        if st.button("Predict subscription", type="primary", use_container_width=True):
            clear_result()
            try:
                st.session_state.result = predict_customer(values)
            except ValueError as exc:
                st.session_state.error = str(exc)
        if "error" in st.session_state:
            st.error(st.session_state.error)
        elif "result" in st.session_state:
            result = st.session_state.result
            st.metric("Predicted class", result["prediction"])
            left, right = st.columns(2)
            left.metric("Uncalibrated score", f"{result['score']:.3f}")
            right.metric("Threshold", f"{result['threshold']:.2f}")
            st.progress(result["score"])
            st.caption("A score at or above the threshold gives a Yes prediction.")
        else:
            st.caption("Run the model to see the predicted class and score.")
        st.info("The score is not a probability. Do not use this prototype for real banking decisions.")
    with st.expander("Model limitations"):
        st.write("This Random Forest uses historical Portuguese campaign data. It excludes call duration "
                 "and the current campaign count. It can miss subscribers and flag non-subscribers. "
                 "Performance on current customers is unknown.")

with st.expander("Which inputs matter most to the model?"):
    reports = Path(__file__).resolve().parent / "reports"
    st.image((reports / "feature_importance.svg").read_text(encoding="utf-8"))
    st.caption("Each bar combines all encoded columns for one input. The previous contact "
               "interval includes the derived contact indicator. Importance describes the "
               "whole forest and gives no direction or causal effect for an individual. "
               "Inputs with many possible values can receive more weight.")
    st.download_button("Download all 18 importance scores",
                       (reports / "feature_importance.csv").read_bytes(),
                       file_name="feature_importance.csv", mime="text/csv")
