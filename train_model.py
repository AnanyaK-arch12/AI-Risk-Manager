
import pandas as pd
import joblib
import json

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix
)


# Load dataset
df = pd.read_csv("data/ieee_cis/creditcard.csv")

print("Dataset loaded successfully!")
print("Shape:", df.shape)


# Separate features and target
X = df.drop("Class", axis=1)
y = df["Class"]

print("Features shape:", X.shape)
print("Target shape:", y.shape)


# Split dataset
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    stratify=y,
    random_state=42
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    stratify=y_temp,
    random_state=42
)

print("Training data:", X_train.shape)
print("Validation data:", X_val.shape)
print("Testing data:", X_test.shape)

print("Fraud in training:", y_train.sum())
print("Fraud in validation:", y_val.sum())
print("Fraud in testing:", y_test.sum())


# Scale features for Logistic Regression
scaler = StandardScaler()

X_train_scaled = pd.DataFrame(
    scaler.fit_transform(X_train),
    columns=X_train.columns
)

X_val_scaled = pd.DataFrame(
    scaler.transform(X_val),
    columns=X_val.columns
)

X_test_scaled = pd.DataFrame(
    scaler.transform(X_test),
    columns=X_test.columns
)

print("Feature scaling completed!")


# Logistic Regression
logistic_model = LogisticRegression(
    max_iter=2000,
    solver="liblinear",
    class_weight="balanced"
)

logistic_model.fit(
    X_train_scaled,
    y_train
)

print("Logistic Regression trained!")


logistic_val_prob = logistic_model.predict_proba(
    X_val_scaled
)[:, 1]

logistic_pr_auc = average_precision_score(
    y_val,
    logistic_val_prob
)

print(
    f"Logistic Regression PR-AUC: "
    f"{logistic_pr_auc:.4f}"
)


# Random Forest
random_forest_model = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

random_forest_model.fit(
    X_train,
    y_train
)

print("Random Forest trained!")


rf_val_prob = random_forest_model.predict_proba(
    X_val
)[:, 1]

rf_pr_auc = average_precision_score(
    y_val,
    rf_val_prob
)

print(
    f"Random Forest PR-AUC: "
    f"{rf_pr_auc:.4f}"
)


# Model comparison
print("\nModel Comparison:")

print(
    f"Logistic Regression PR-AUC: "
    f"{logistic_pr_auc:.4f}"
)

print(
    f"Random Forest PR-AUC:       "
    f"{rf_pr_auc:.4f}"
)


# Threshold comparison
thresholds = [0.10, 0.20, 0.30, 0.40, 0.50]

print(
    "\nRandom Forest validation "
    "threshold comparison:"
)

for threshold in thresholds:

    predictions = (
        rf_val_prob >= threshold
    ).astype(int)

    precision = precision_score(
        y_val,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_val,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_val,
        predictions,
        zero_division=0
    )

    print(
        f"Threshold: {threshold:.2f} | "
        f"Precision: {precision:.3f} | "
        f"Recall: {recall:.3f} | "
        f"F1: {f1:.3f}"
    )


# Final test prediction
rf_test_prob = random_forest_model.predict_proba(
    X_test
)[:, 1]

final_threshold = 0.50

rf_test_pred = (
    rf_test_prob >= final_threshold
).astype(int)


# Final metrics
test_precision = precision_score(
    y_test,
    rf_test_pred,
    zero_division=0
)

test_recall = recall_score(
    y_test,
    rf_test_pred,
    zero_division=0
)

test_f1 = f1_score(
    y_test,
    rf_test_pred,
    zero_division=0
)

test_pr_auc = average_precision_score(
    y_test,
    rf_test_prob
)


# Confusion matrix
cm = confusion_matrix(
    y_test,
    rf_test_pred
)


print("\nFINAL TEST RESULTS")
print("------------------")

print(
    f"Threshold: {final_threshold:.2f}"
)

print(
    f"Precision: {test_precision:.4f}"
)

print(
    f"Recall:    {test_recall:.4f}"
)

print(
    f"F1-score:  {test_f1:.4f}"
)

print(
    f"PR-AUC:    {test_pr_auc:.4f}"
)


print("\nCONFUSION MATRIX")
print("----------------")
print(cm)


# Save metrics
metrics = {
    "threshold": float(final_threshold),
    "precision": float(test_precision),
    "recall": float(test_recall),
    "f1_score": float(test_f1),
    "pr_auc": float(test_pr_auc)
}

with open(
    "models/test_metrics.json",
    "w"
) as file:

    json.dump(
        metrics,
        file,
        indent=4
    )


# Save confusion matrix
confusion_data = {
    "true_negative": int(cm[0][0]),
    "false_positive": int(cm[0][1]),
    "false_negative": int(cm[1][0]),
    "true_positive": int(cm[1][1])
}

with open(
    "models/confusion_matrix.json",
    "w"
) as file:

    json.dump(
        confusion_data,
        file,
        indent=4
    )


# Save model and scaler
joblib.dump(
    random_forest_model,
    "models/fraud_model.pkl"
)

joblib.dump(
    scaler,
    "models/scaler.pkl"
)


print("\nModel saved successfully!")
print("Scaler saved successfully!")
print("Test metrics saved successfully!")
print("Confusion matrix saved successfully!")

