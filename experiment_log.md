# Experiment log (updated audit)

All development experiments were executed from `run_experiments.py` on the fixed stratified training/validation split. Results in `reproduced/` are the new reproducible record. `reports/` preserves prior corrected tables and figures; small KNN ranking-metric differences can arise from tied distances and implementation ordering. Final test metrics reproduced exactly, without retuning.

| Experiment | Comparison / unsuccessful trials | Finding |
|---|---|---|
| 0 | Majority baseline versus five initial models | Baseline F1=0 despite ~89% accuracy. |
| 1 | Raw vs scaled KNN/SVM | Raw SVM predicts only the majority class; scaling improves F1. |
| 2 | All 62 transformed features, MI top 30, PCA 95% variance | PCA reduced dimensions to 27; F1 did not improve. MI selection improved KNN but not LR. |
| 3 | Grid searches, all candidates saved in `grid_*.csv`; decision tree depth 1 to unlimited | Shallow unweighted tree has F1=0; unrestricted tree overfits; several alternatives do not improve CV F1. |
| 4 | Default vs OOF-F1/cost thresholds | RF remained at 0.50; LR improved at 0.60. Costs FP+3FN are hypothetical. |
| 5 | Missingness, noise, repeated CV and simulated covariate mixture shift | RF more robust to missingness, LR to noise; both lose F1 in high-rate-enriched samples. |
| KNN | NumPy vs library on identical input, small exact examples | 617/618 predictions match; verified equal-distance neighbor boundary explains one different classification. |
| Final | Locked RF refit on train+validation and original test metrics reproduced | F1=0.42466; 31 TP, 36 FN, 48 FP, 503 TN. No retuning. |

Additional app audit: moved the feature engineering function into an importable module to fix serialization; corrected the handling of `pdays=999` with prior unsuccessful contacts; removed misleading probability wording. 14 core/HTTP tests passed, including a new regression test for both demo predictions. The default Streamlit AppTest passed. No visual browser check was performed.

The verification run reproduced all 98 grid candidates' scores and parameters. Timing columns varied. The regenerated KNN agreement JSON omitted the archived manual tie annotation but reproduced the same mismatch count. The retrained model matched the supplied artifact byte for byte.

## Follow-up application verification

The follow-up changes added the grouped forest importance view, performance dashboard, input validation and UI regression coverage without retuning the locked model. The latest recorded run passed 22 core/HTTP tests and 5 Streamlit AppTests; see [application test log](application_test_log.txt). Dashboard rankings come from Experiment 3 (before threshold selection), while the final test tab displays the locked model's already-published held-out metrics. Browser layout was not visually verified. These checks do not constitute a new experiment or performance improvement.
