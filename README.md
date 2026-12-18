# Bank Marketing Decision Support System

Academic Data Mining & Machine Learning project that predicts whether a hypothetical customer will subscribe to a term deposit **before the current marketing call**. It includes a reproducible experimental workflow, a saved Random Forest pipeline, an interactive Streamlit prediction interface and a model performance dashboard.

This is a learning prototype, not a banking or financial eligibility system. The model score is uncalibrated and should not be treated as a customer's probability of subscription.

## Quick start

Use Python 3.12 or 3.13. Clone this repository, open the directory containing `app.py`, and create a virtual environment. Python 3.12.16 and Streamlit 1.68.0 were used for the recorded automated tests.

**Windows (PowerShell)**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

**Linux / macOS**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Open the local URL printed by Streamlit (normally http://localhost:8501). Training is not required: the repository includes the saved model. Stop the server with Ctrl+C. If the model cannot be loaded, run `train_final_model.py` with the same virtual environment's Python interpreter and launch Streamlit again.

### Using the application

1. On the main page, load **No prior contact** or **Prior campaign success**, or edit a hypothetical profile using the grouped fields.
2. Click **Predict subscription**. The prediction panel shows the class, score and threshold. Editing a field clears the previous prediction; **Reset to defaults** restores the default profile.
3. Expand **Which inputs matter most to the model?** for the grouped feature-importance chart and downloadable CSV.
4. Open **Model Performance** from the sidebar. The Final test tab presents held-out metrics, confusion matrix and ROC curve. Validation comparison ranks five tuned models by a selectable metric and supports CSV export.

Saved examples for a quick demonstration:

| Profile | Expected class | Model score (rounded) |
|---|---|---:|
| No prior contact | No | 0.230 |
| Prior campaign success | Yes | 0.973 |

The decision threshold is 0.50. The exact inputs and expected outputs are in [demo_examples.json](demo_examples.json).

**Fallback preview:** if Streamlit is unavailable, install `requirements-core.txt` and run `python local_preview.py` in the virtual environment. Open http://127.0.0.1:8502. This is a simpler local HTTP preview using the same inference and validation functions, not the official course interface.

## Dataset and architecture

| Dataset property | Value |
|---|---:|
| Source file | bank-additional.csv |
| Total records | 4,119 |
| Original input features | 20 |
| Target | y (yes / no) |
| Subscribers / non-subscribers | 451 / 3,668 |
| Training / validation / test | 2,883 / 618 / 618 |
| Split type | Stratified, seed 42 |

Detailed field definitions: [data dictionary](data_dictionary.md). Split indices and whole-file inventory: [fixed indices](reproduced/fixed_split_indices.csv), [dataset inventory](reproduced/dataset_inventory.json).

The project removes `duration` and `campaign` to avoid relying on information that is not safely available at the intended prediction time. The remaining 18 inputs are transformed into 62 encoded columns, including a derived indicator for whether the previous contact interval is recorded. Preprocessing handles the `pdays=999` sentinel, imputes values, scales numerical fields and one-hot encodes categorical fields. Transformers are fitted inside the training pipeline to prevent leakage across evaluation splits.

```mermaid
flowchart TD
    A["bank-additional.csv"] --> B["Fixed stratified split"]
    B --> C["Training data: 2,883"]
    B --> D["Validation data: 618"]
    B --> E["Held-out test: 618"]
    C --> F["Training-only EDA, preprocessing and cross-validation"]
    F --> G["Five classifier families and hyperparameter tuning"]
    D --> H["Validation, threshold and robustness comparison"]
    G --> H
    H --> I["Lock Random Forest and threshold"]
    C --> J["Refit on training + validation: 3,501"]
    D --> J
    I --> J
    J --> K["Saved preprocess + classifier pipeline"]
    K --> L["Final test evaluation"]
    E --> L
    M["Validated user inputs"] --> N["Prediction interface"]
    K --> N
    K --> O["Grouped feature importance"]
    L --> P["Model Performance dashboard"]
    H --> P
```

## Model comparison

The majority-class baseline has about 89% accuracy but F1 = 0, so accuracy alone is insufficient for this imbalanced dataset. The following table shows Experiment 3 on the **same 618 validation records**, after hyperparameter tuning and before threshold optimization. Values are rounded to four decimals.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| KNN | 0.8932 | 0.5313 | 0.2500 | 0.3400 | 0.7254 |
| Decision Tree | 0.8803 | 0.4583 | 0.4853 | 0.4714 | 0.7072 |
| Random Forest | 0.8851 | 0.4810 | 0.5588 | 0.5170 | 0.8103 |
| Logistic Regression | 0.8414 | 0.3729 | 0.6471 | 0.4731 | 0.8021 |
| SVM | 0.8592 | 0.4078 | 0.6176 | 0.4912 | 0.7580 |

[Full comparison](reproduced/experiment_03_hyperparameter_tuning.csv) · [Threshold comparison](reproduced/experiment_04_threshold_evaluation.csv) · [Experiment log](experiment_log.md)

After threshold optimization, Logistic Regression reaches a slightly higher validation F1 (0.5200 at 0.60) than Random Forest (0.5170 at 0.50). The final choice considers repeated-CV stability, ROC-AUC and resilience to missing values as well as F1. Logistic Regression remains better at resisting injected numerical noise. See the [selection rationale](reports/final_model_selection_note.txt).

**Locked Random Forest:** 100 trees, maximum depth 8, minimum leaf size 3, balanced_subsample class weights, seed 42, decision threshold 0.50. It is refit on training plus validation data without accessing test labels.

## Final held-out evaluation

These are the already-published metrics on the **separate 618 test records**; they are not the validation comparison above.

| Metric | Value |
|---|---:|
| F1 | 0.4247 |
| Precision | 0.3924 |
| Recall | 0.4627 |
| Accuracy | 0.8641 |
| ROC-AUC | 0.7505 |
| Average Precision | 0.3729 |

| Actual / predicted | No | Yes |
|---|---:|---:|
| No | 503 | 48 |
| Yes | 36 | 31 |

The model detected 31 of 67 subscribers, missed 36 and flagged 48 non-subscribers. This trade-off is important when interpreting its usefulness; high accuracy alone does not guarantee good minority-class detection.

<table>
  <tr>
    <td><img src="reports/final_test_confusion_matrix.png" alt="Final test confusion matrix" width="400"></td>
    <td><img src="reports/final_test_roc_curve.png" alt="Final test ROC curve" width="400"></td>
  </tr>
</table>

These are the saved evaluation figures also displayed in the dashboard, not screenshots of the running interface. [Full evaluation JSON](reports/final_test_evaluation.json); the historical JSON field `PR-AUC` denotes Average Precision.

### Feature importance

![Top 10 grouped Random Forest input importances](reports/feature_importance.svg)

The chart sums impurity-based importance across all encoded columns belonging to each original input, grouping 62 transformed columns into 18 inputs. The three highest ranked are number of employees (16.28%), Euribor 3-month rate (14.86%) and employment variation rate (10.50%). These are global model importances, not directions of effect, explanations of an individual prediction or causal effects. Features with many categories or values may receive disproportionate weight. [All 18 scores](reports/feature_importance.csv).

## Repository structure

| File / folder | Purpose |
|---|---|
| `bank-additional.csv`, `data_dictionary.md` | Dataset and field reference |
| `common.py`, `preprocessing.py` | Fixed split, shared metrics, feature engineering and model factories |
| `eda.py`, `knn_from_scratch.py`, `run_experiments.py` | Training-only EDA, NumPy KNN and development experiments |
| `train_final_model.py`, `final_bank_marketing_model.joblib` | Refit script and locked portable model |
| `prediction.py`, `streamlit_input_schema.json`, `demo_examples.json` | Input validation, prediction and reproducible examples |
| `app.py`, `pages/1_Model_Performance.py`, `local_preview.py` | Prediction interface, evaluation dashboard and fallback |
| `feature_importance.py` | Rebuild grouped forest importance reports |
| `reports/`, `reproduced/` | Archived corrected results and reproduced experiment outputs |
| `test_project.py`, `test_streamlit.py` | Core, HTTP and Streamlit regression tests |

## Reproduce and verify

Run these commands with the environment created in Quick start (replace `python` with its Python path if it is not activated).

```bash
python -m unittest -v test_project
python test_streamlit.py
```

All 22 core/HTTP tests and 5 Streamlit AppTest tests passed in the recorded verification. Coverage includes split isolation, leakage prevention, numeric and categorical validation, inconsistent previous-contact inputs, duplicate HTTP fields, NumPy KNN ties, both saved profiles, stale prediction clearing, reset and dashboard rankings. See [recorded test output](application_test_log.txt) and [UI verification notes](ui_verification_notes.txt). AppTest verifies interface behavior, not browser layout; the visual browser check remains outstanding.

Optional experiment/reproduction commands:

| Command | Purpose |
|---|---|
| `python eda.py` | Rebuild training-only EDA, dataset inventory and split indices |
| `python run_experiments.py` | Reproduce all 98 development grid candidates and experiment tables |
| `python run_experiments.py --only shift` | Run only the simulated covariate-shift experiment |
| `python train_final_model.py` | Rebuild the locked artifact without evaluating the test set |
| `python train_final_model.py --reproduce-test` | Reproduce already-published final metrics only |
| `python feature_importance.py` | Regenerate the importance CSV and SVG from the saved forest |

Run experiments in a working copy: generated files are overwritten, including timing columns and the previously annotated KNN agreement file. The full development experiment source is available in `run_experiments.py`. The held-out test has already been evaluated; do not use it to tune. OOF threshold estimates after hyperparameter selection are not fully independent; repeated outer CV nests threshold selection but reuses the earlier selected hyperparameters.

## Limitations and contributions

- Historical Portuguese campaign data may not generalize to present-day customers. Real-world temporal drift was not measured; the shift study is a simulated change in observed validation covariates.
- The score is uncalibrated; real costs are unknown. FP + 3FN is an illustrative error-cost function, not a financial estimate.
- `pdays` is excluded from synthetic missingness to preserve sentinel semantics; unsuccessful previous contacts may coexist with `pdays=999`.
- Model results are locked. The interface and documentation improvements do not imply improved predictive performance.
- See [CONTRIBUTIONS.md](CONTRIBUTIONS.md) for repository history and AI assistance. The standalone course report is outside this repository.

**Data source:** Moro, Cortez and Rita (2014), [A Data-Driven Approach to Predict the Success of Bank Telemarketing](https://doi.org/10.1016/j.dss.2014.03.001). See [dataset documentation](dataset_documentation.txt).
