import pandas as pd
import joblib
import numpy as np
import time

print("Loading dataset...")

dataset_url = (
    "https://huggingface.co/datasets/"
    "ananyak2006/ai-risk-manager-data/resolve/main/"
    "creditcard.csv"
)

df = pd.read_csv(dataset_url)

print(f"Dataset loaded: {len(df):,} transactions")

print("Loading model...")

model = joblib.load("models/fraud_model.pkl")

X = df.drop("Class", axis=1)

print("Starting prediction...")
print("This may take a few minutes ONE TIME.")

start = time.time()

probabilities = model.predict_proba(X)[:, 1]

elapsed = time.time() - start

print(f"Prediction completed in {elapsed:.2f} seconds")

np.save(
    "models/all_probabilities.npy",
    probabilities
)

print("Saved:")
print("models/all_probabilities.npy")

print(f"Saved {len(probabilities):,} probabilities")