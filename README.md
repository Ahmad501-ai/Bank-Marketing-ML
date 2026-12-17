# Bank Marketing Decision Support System — runnable project

Academic prototype for Data Mining & Machine Learning. Uses only `bank-additional.csv` (4,119 rows). Final model: Random Forest, 100 trees, max_depth=8, min_samples_leaf=3, balanced_subsample, seed 42; score threshold 0.50. Excludes `duration` and `campaign` conservatively. No financial eligibility decisions: output is an uncalibrated model score for a hypothetical marketing example.

## 1. Start on Windows (VS Code terminal)

Use Python 3.12 or 3.13. Clone the repository or extract the ZIP and open the directory containing app.py in VS Code. In its terminal:

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

If you have Python 3.12, use `py -3.12` on the first line. Open the local URL Streamlit prints (usually http://localhost:8501). Click **Predict subscription**. No training is necessary to launch. Stop with Ctrl+C. If the serialized model cannot load, use `.venv\Scripts\python.exe train_final_model.py`, then launch again.

For macOS/Linux: `python3 -m venv .venv`, then `.venv/bin/python -m pip install -r requirements.txt`, then `.venv/bin/python -m streamlit run app.py`.

## 2. Alternative local preview (not the official course interface)

If Streamlit is unavailable, install `requirements-core.txt` and run `python local_preview.py` in the same environment. Open http://127.0.0.1:8502. This uses the same actual model and input validation. The HTTP endpoint was tested, including real positive and negative predictions. Streamlit 1.68.0 passed the automated default submission check on Python 3.12.16. Run `python test_streamlit.py` to repeat it. Visual browser layout remains unchecked.

## 3. Reproduce and test

- `python eda.py`: rebuild the data inventory, training-only EDA and fixed split indices.
- `python -m unittest -v test_project`: fixed split, leakage, real inference, input validation, KNN correctness, local HTTP requests.
- `python train_final_model.py`: regenerate the portable artifact without reading test outcomes.
- `python train_final_model.py --reproduce-test`: reproduce already-published final metrics, never use these to choose new settings.
- `python run_experiments.py`: rebuild all development experiment tables into `reproduced/` (grid search is computationally intensive).
- `python run_experiments.py --only shift`: supplemental distribution-shift experiment only.

`preprocessing.py` contains importable feature engineering and shared pipeline factories; `common.py` contains fixed splitting, model definitions and metrics; `prediction.py` contains the inference and validation layer; `app.py` is the official Streamlit interface. `reports/` preserves earlier corrected results; `reproduced/` contains this run's outputs, including all grid-search candidates. The full source of experiments is now in `run_experiments.py`. No final test labels enter this script's model decisions. An OOF threshold selected after hyperparameter tuning is not a fully independent performance estimate; the fixed holdout is the final evaluation. Repeated outer CV uses previously chosen hyperparameters, nesting threshold selection only. “Average Precision” is used instead of the ambiguous prior “PR-AUC” label.

## 4. Known limitations / submission status

- Real-world temporal drift has not been measured; distribution shift is an observed-covariate mixture simulation on validation, not future data.
- Historic data from Portugal, uncalibrated score, no causal or production claim. Actual error costs are unavailable; FP+3FN is illustrative.
- `pdays` was excluded from synthetic missingness because its sentinel requires careful handling; `previous` may be positive even with `pdays=999`.
- Final held-out metrics were reproduced exactly, without changing the locked model. The test has already been evaluated; do not tune after viewing it.
- See [CONTRIBUTIONS.md](CONTRIBUTIONS.md) for the import history and AI assistance. A standalone course report is outside this repository.

## 5. Verification and results

All 14 core and HTTP tests passed, including both saved demo examples. The separate Streamlit AppTest also passed. See [test output](application_test_log.txt) and [UI notes](ui_verification_notes.txt).

The locked model correctly identified 31 of 67 subscribers on 618 held-out examples, with 48 false positives. F1 was 0.4247 and ROC-AUC was 0.7505. [Full evaluation](reports/final_test_evaluation.json).

Run experiments in a working copy. They overwrite generated files, including timing columns and the manually annotated KNN agreement file. The original annotation is preserved in Git.

Data source — Moro, Cortez and Rita (2014), [A Data-Driven Approach to Predict the Success of Bank Telemarketing](https://doi.org/10.1016/j.dss.2014.03.001). See [dataset documentation](dataset_documentation.txt).
