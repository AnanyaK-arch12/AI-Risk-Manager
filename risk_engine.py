import joblib

model = joblib.load(
    "models/fraud_model.pkl"
)


def assess_risk(transaction):


    fraud_probability = model.predict_proba(
        transaction
    )[0][1]


    
    risk_score = fraud_probability * 100


    
    if risk_score < 20:

        risk_level = "LOW"

        recommendation = (
            "APPROVE / NORMAL MONITORING"
        )

    elif risk_score < 50:

        risk_level = "MEDIUM"

        recommendation = (
            "MONITOR TRANSACTION"
        )

    elif risk_score < 80:

        risk_level = "HIGH"

        recommendation = (
            "REVIEW TRANSACTION"
        )

    else:

        risk_level = "VERY HIGH"

        recommendation = (
            "ADDITIONAL VERIFICATION REQUIRED"
        )


    
    return {
        "fraud_probability": fraud_probability,
        "risk_score": risk_score,
        "risk_level": risk_level,
        "recommendation": recommendation
    }