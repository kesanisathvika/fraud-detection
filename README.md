# Auto-Insurance Fraud Detection

FraudShield is a Streamlit decision-support dashboard for historical, anonymised auto-insurance claims. It scores claims for investigator review; it does not prove fraud or automate claims decisions.

## Run

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Upload a labelled CSV. The included synthetic [test dataset](data/test/insurance_fraud_test_data.csv) can be used to verify the dashboard.

## Data contract

The dashboard does not require a fixed column layout. It automatically finds a recognizable binary fraud target, including `fraud reported`, `is_fraud`, and common `fraud_*` variants. Supported labels are Y/N, Yes/No, True/False, 1/0, fraud/genuine, and similar common binary values. It stops with a clear validation error if it cannot find a suitable target.

For the expected anonymised dataset, `fraud reported` is mapped from Y/N to 1/0 and `claim_number` is excluded as an identifier. Other likely ID fields are also excluded. Numeric and categorical fields are inferred, missing values are imputed within the model pipeline, and date-named fields are converted into calendar components.

The app detects a recognizable claim-value field (for example, `total_claim` or `claim_amount`) for financial analysis. If none is present it still trains and clearly marks financial values as unavailable.

## Dashboard

- Fraud Detection: validation and cached model training.
- Claim Risk Analysis: per-claim fraud probability, 0–100 risk score, risk band, and investigation flag.
- Fraud Trends: outcome mix and time trends when a date is available.
- Financial Impact: held-out claim-value exposure and correctly prioritised fraud value.
- Model Performance: Logistic Regression and XGBoost metrics on the same stratified 80/20 test split, including PR-AUC, a comparison chart, confusion matrices, ROC curves, validation-threshold evidence, and XGBoost feature importance. Logistic Regression provides an interpretable linear comparison with XGBoost.
- Regulatory Compliance: a separate Australian Insurance Contracts Act 1984 and Privacy Act 1988 checklist.

The comparison is cached by the exact uploaded file, so Streamlit reruns and repeat comparisons do not retrain it. It selects class weighting and a review threshold on training-only validation data, with a specificity guardrail to avoid flagging almost every claim. The displayed metrics are calculated from the untouched test split and are never altered manually.

## Governance

Use model output only to prioritise human investigation. Complete privacy, security, retention, fairness, audit, and legal review before any operational use. The compliance material is a prototype checklist, not legal advice.
