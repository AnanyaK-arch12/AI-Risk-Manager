# 🛡️ AI Risk Manager

AI-powered fraud risk assessment and transaction risk management system.

## 🚀 Overview

AI Risk Manager is a machine-learning-based fraud detection prototype designed to assess transaction risk and help identify potentially fraudulent transactions.

The system uses a Random Forest classifier to estimate fraud probability and converts the prediction into an interpretable risk score and risk level.

It also provides model explanations using SHAP and an interactive Streamlit dashboard for transaction investigation.

## 🎯 Problem

Financial transaction systems need to identify potentially fraudulent activity while minimizing unnecessary intervention on legitimate transactions.

This project demonstrates a defensive AI workflow that:

- Detects potentially fraudulent transactions
- Estimates fraud probability
- Assigns a risk score from 0–100
- Categorizes transactions into risk levels
- Provides model-level and transaction-level explanations
- Shows precision, recall, F1-score and PR-AUC
- Provides a transaction investigation dashboard

## 🧠 Machine Learning Approach

The project uses:

- Random Forest Classifier
- Logistic Regression baseline
- Stratified train/validation/test split
- Class-weight balancing
- Probability-based risk scoring
- SHAP explainability

### Risk levels

| Risk Level | Fraud Probability |
|---|---:|
| 🟢 LOW | < 20% |
| 🟡 MEDIUM | 20% – < 50% |
| 🟠 HIGH | 50% – < 80% |
| 🔴 VERY HIGH | ≥ 80% |

## 📊 Model Evaluation

The model is evaluated on a held-out test set.

Current test results:

| Metric | Result |
|---|---:|
| Precision | 94.92% |
| Recall | 75.68% |
| F1 Score | 84.21% |
| PR-AUC | 80.85% |

Confusion matrix:

| | Predicted Legitimate | Predicted Fraud |
|---|---:|---:|
| Actual Legitimate | 42,645 | 3 |
| Actual Fraud | 18 | 56 |

These metrics are reported from the current trained model and test split.

## 🔎 Explainability

The application provides two forms of analysis:

### Model Feature Importance

Shows which features contribute most to the Random Forest model overall.

### SHAP Explanation

SHAP is used to explain how individual features influence the model's prediction for a selected transaction.

Positive SHAP values push the prediction toward the fraud class, while negative SHAP values push it toward the legitimate class.

## 📊 Dashboard

The Streamlit dashboard provides:

- Risk overview
- Transaction analysis
- Fraud probability
- Risk score
- Risk level
- Risk recommendation
- Dataset verification
- Feature importance
- Transaction anomaly analysis
- SHAP explanations
- Risk distribution
- Model performance
- Confusion matrix
- Top high-risk transactions
- Risk transaction explorer
- Filtered CSV report
- Dataset analytics

## 🏗️ Architecture

```text
Transaction Dataset
        │
        ▼
Data Exploration
        │
        ▼
Train / Validation / Test Split
        │
        ▼
Machine Learning Models
 ┌──────┴────────┐
 │               │
 ▼               ▼
Logistic      Random Forest
Regression    Classifier
 │               │
 └──────┬────────┘
        ▼
Fraud Probability
        │
        ▼
Risk Engine
        │
 ┌──────┼─────────────┐
 ▼      ▼             ▼
Score  Risk Level  Recommendation
        │
        ▼
SHAP Explanation
        │
        ▼
Streamlit Dashboard