# Customer Churn Prediction

Customer Churn Prediction using ML (Random Forest, Logistic Regression, XGBoost) with SHAP explainability and business impact analysis.

Built on the [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) dataset — 7,043 customers, 21 features — to predict which customers are likely to cancel their service and quantify the revenue at stake.

## Key Results

| Metric | Value |
|---|---|
| Churn rate | 26.54% (1,869 of 7,043 customers) |
| Best model | Logistic Regression |
| Best ROC-AUC | 0.8400 |
| Churner recall (best model) | 80.2% |
| Annual revenue at risk | $1,669,570 |
| Projected retention program ROI | 1.8x |

## Highlights

- **Three models compared head-to-head** on an identical 80/20 stratified split — Random Forest, Logistic Regression, and XGBoost.
- **5-fold cross-validation** confirms results are stable (std. dev. under 1.5% across all folds), not an artifact of one lucky split.
- **Recall over raw accuracy**: Random Forest scores higher on accuracy (78.5%) but only catches 47% of customers who actually churn. Logistic Regression trades a few points of accuracy for catching 80% of real churners — the metric that matters for a retention program.
- **SHAP explainability** identifies the top drivers of churn at the individual-prediction level, not just in aggregate.
- **Business impact translation**: model output is converted into dollar figures — revenue lost, retention program cost, and expected ROI — not just model metrics.

## What Drives Churn

| Factor | Signal |
|---|---|
| Tenure | Strongest predictor (r = -0.35) — newer customers churn far more |
| Monthly charges | Higher bills correlate with higher churn (r = +0.19) |
| Contract type | Month-to-month customers churn at 42.7% vs. 26.5% baseline |
| Tenure ≤ 12 months | Churn at 47.4% |
| Above-median monthly charges | Churn at 35.2% |

## Repository Contents

```
├── customer_churn_prediction___business_impact_analysis.py   # Full analysis script
├── Customer_Churn_Prediction___Business_Impact_Analysis.ipynb # Executed notebook
└── README.md
```

## Methodology

1. **Data cleaning** — handled missing/malformed `TotalCharges`, encoded target variable
2. **Feature engineering** — tenure groups, total services subscribed, spend-per-tenure-month
3. **Exploratory analysis** — churn distribution, contract type, tenure, monthly charges, correlation heatmap
4. **Modeling** — Random Forest, Logistic Regression, and XGBoost, all class-balanced
5. **Evaluation** — accuracy, ROC-AUC, confusion matrices, ROC curves, 5-fold cross-validation
6. **Explainability** — feature importance + SHAP summary plots for the winning model
7. **Business impact** — revenue lost to churn, targeted retention program cost/benefit, ROI

## Model Comparison

| Model | Accuracy | ROC-AUC | Recall (Churned) |
|---|---|---|---|
| Random Forest | 78.5% | 0.8232 | 47.1% |
| **Logistic Regression** ⭐ | 73.9% | **0.8400** | **80.2%** |
| XGBoost | 75.6% | 0.8155 | 63.4% |

## Business Impact

- **Monthly revenue lost to churn**: $139,131
- **Annual revenue lost to churn**: $1,669,570
- **Targeted retention pilot** (500 highest-risk customers, $250,000 investment): projected to save $446,648 → **1.8x ROI**
- **Scaled 10–20% churn reduction**: estimated $166,957–$333,914 in annual savings

## Tech Stack

`Python` · `pandas` · `scikit-learn` · `XGBoost` · `SHAP` · `Plotly` · `Matplotlib` · `Seaborn`

## Running This Project

1. Download the [Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) and place it at the path referenced in the script (or update the path)
2. Install dependencies: `pip install pandas numpy scikit-learn xgboost shap plotly matplotlib seaborn`
3. Run the notebook or script top to bottom

## License

This project is for educational and portfolio purposes. Dataset provided by Kaggle.
