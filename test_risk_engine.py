import pandas as pd

from risk_engine import assess_risk



df = pd.read_csv(
    "data/ieee_cis/creditcard.csv"
)

print("Dataset loaded successfully!")


X = df.drop(
    "Class",
    axis=1
)



transaction = X.iloc[[6108]]



result = assess_risk(
    transaction
)


print("\n================================")
print("       AI RISK MANAGER")
print("================================")

print(
    f"Fraud Probability: "
    f"{result['fraud_probability']:.2%}"
)

print(
    f"Risk Score: "
    f"{result['risk_score']:.2f}/100"
)

print(
    f"Risk Level: "
    f"{result['risk_level']}"
)

print(
    f"Recommendation: "
    f"{result['recommendation']}"
)

print("================================")