CORRECTED BANK MARKETING PROJECT AUDIT

Dataset: bank-additional.csv (4,119 records, 20 input attributes + target).
Prediction point: before the current call.
Excluded features: duration and campaign.
Reason: bundled dataset documentation says duration is unavailable before the call and campaign includes the last contact.
Split: stratified 70/15/15 with random_state=42 (2,883 train; 618 validation; 618 test).
All five experiments were rerun after excluding the two unavailable-at-prediction-time features.
The test set was used once for the final evaluation after selecting Random Forest.
See audit_summary.json and experiment CSV files for detailed results.
