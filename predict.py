import joblib
import pandas as pd


model = joblib.load("models/fraud_model.pkl")

print("AI Risk Manager loaded successfully!")


df = pd.read_csv("data/ieee_cis/creditcard.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)


X = df.drop("Class", axis=1)
y = df["Class"]


legitimate_indices = df.index[df["Class"] == 0][:5]

fraud_indices = df.index[df["Class"] == 1][:5]

transaction_indices = list(legitimate_indices) + list(fraud_indices)


print("\n================================")
print("       AI RISK ASSESSMENTS")
print("================================")


for index in transaction_indices:

    
    transaction = X.iloc[[index]]

    
    actual_class = y.iloc[index]



    fraud_probability = model.predict_proba(
        transaction
    )[0][1]


    risk_score = fraud_probability * 100



    if risk_score < 20:

        risk_level = "LOW"

    elif risk_score < 50:

        risk_level = "MEDIUM"

    elif risk_score < 80:

        risk_level = "HIGH"

    else:

        risk_level = "VERY HIGH"



    if risk_level == "LOW":

        recommendation = "APPROVE / NORMAL MONITORING"

    elif risk_level == "MEDIUM":

        recommendation = "MONITOR TRANSACTION"

    elif risk_level == "HIGH":

        recommendation = "REVIEW TRANSACTION"

    else:

        recommendation = "ADDITIONAL VERIFICATION REQUIRED"



    print("\n--------------------------------")
    print(f"Transaction Index: {index}")
    print("--------------------------------")

    print(f"Fraud Probability: {fraud_probability:.6f}")

    print(f"Risk Score: {risk_score:.2f}/100")

    print(f"Risk Level: {risk_level}")

    print(f"Recommendation: {recommendation}")


    if actual_class == 1:

        print("Actual Status: FRAUD")

    else:

        print("Actual Status: LEGITIMATE")



print("\n================================")
print("All transactions analyzed!")
print("================================")