import pandas as pd

from risk_engine import assess_risk


def test_assess_risk():
    # Load dataset
    df = pd.read_csv(
        "data/ieee_cis/creditcard.csv"
    )

    # Remove target column
    X = df.drop(
        "Class",
        axis=1
    )

    # Select one transaction
    transaction = X.iloc[[6108]]

    # Run risk assessment
    result = assess_risk(
        transaction
    )

    # Verify returned result
    assert "fraud_probability" in result
    assert "risk_score" in result
    assert "risk_level" in result
    assert "recommendation" in result

    # Verify probability range
    assert 0 <= result["fraud_probability"] <= 1

    # Verify risk score range
    assert 0 <= result["risk_score"] <= 100

    # Verify valid risk level
    assert result["risk_level"] in [
        "LOW",
        "MEDIUM",
        "HIGH",
        "VERY HIGH"
    ]

    # Verify recommendation exists
    assert isinstance(
        result["recommendation"],
        str
    )