import joblib
from sklearn.pipeline import Pipeline

model = joblib.load(
    "models/fraud_model.pkl"
)

scaler = joblib.load(
    "models/scaler.pkl"
)


print("Model loaded successfully!")
print("Scaler loaded successfully!")


risk_pipeline = Pipeline(
    steps=[
        ("scaler", scaler),
        ("model", model)
    ]
)


joblib.dump(
    risk_pipeline,
    "models/risk_pipeline.pkl"
)


print("Risk pipeline created successfully!")

print(
    "Saved to: models/risk_pipeline.pkl"
)