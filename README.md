# Customer Churn Prediction

Predicting which telecom customers are likely to cancel their subscription, using machine learning on the Telco Customer Churn dataset (7,043 customers).

## Problem

Customer churn is expensive — acquiring a new customer costs far more than keeping an existing one. This project identifies customers at high risk of canceling, so a business could target them with retention offers before they leave.

## Approach

- Cleaned the data: found that `TotalCharges` was stored as text instead of numbers, traced the cause to 11 brand-new customers with `tenure = 0` who had no billing history yet, and filled those gaps with their `MonthlyCharges` value.
- Explored churn drivers with real hypothesis testing: contract type and tenure both showed a strong relationship with churn (month-to-month customers churned at ~15x the rate of two-year customers).
- Encoded categorical features with one-hot encoding and split the data 80/20, using stratified sampling to preserve the 73/27 class imbalance in both sets.
- Compared Logistic Regression against Random Forest. The default Random Forest overfit badly (99.8% train accuracy vs 78% test accuracy), so it was tuned (`max_depth`, `min_samples_leaf`) and set to `class_weight='balanced'` to better catch the minority (churn) class.

## Key results

| Model | Accuracy | Precision (churn) | Recall (churn) | F1 (churn) |
|---|---|---|---|---|
| Logistic Regression | 0.81 | 0.66 | 0.57 | 0.61 |
| Random Forest (tuned, balanced) | 0.75 | 0.52 | 0.80 | 0.63 |

**Chose the tuned Random Forest.** In churn prediction, missing an actual churner is a permanent loss, while a false alarm just costs a wasted retention offer — so prioritizing recall over raw accuracy is the right tradeoff for this problem, even though it slightly lowers overall accuracy.

## Key finding

New customers on month-to-month contracts, paying by electronic check, are the highest-risk group for churn. This matches both the exploratory analysis (tenure and contract type were the strongest individual predictors) and the model's own feature importances — the two independently agreed, which is a good sign the model learned real patterns rather than noise.

![Confusion Matrix](confusion_matrix.png)
![Feature Importance](feature_importance.png)

## Tech stack

Python, pandas, scikit-learn, matplotlib

## Live demo

Run the interactive prediction app locally:
\`\`\`bash
streamlit run app.py
\`\`\`
Enter a customer's details and get a live churn prediction with probability.

## How to run

```bash
pip install -r requirements.txt
python 01_explore.py
```