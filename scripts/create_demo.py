from pathlib import Path

import pandas as pd

from src.fraud_model import predict_fraud_batch


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "creditcard_clean.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "demo_transactions.csv"
)


REQUIRED_COLUMNS = (
    ["Time"]
    + [f"V{i}" for i in range(1, 29)]
    + ["Amount"]
)


df = pd.read_csv(
    DATA_FILE
)

model_input = df[
    REQUIRED_COLUMNS
].copy()

probabilities = predict_fraud_batch(
    model_input
)

df["Fraud Probability"] = probabilities


high = df[
    df["Fraud Probability"] >= 0.80
].head(3)

medium = df[
    (df["Fraud Probability"] >= 0.50)
    & (df["Fraud Probability"] < 0.80)
].head(4)

low = df[
    df["Fraud Probability"] < 0.50
].sample(
    n=13,
    random_state=42,
)


demo_df = pd.concat(
    [
        high,
        medium,
        low,
    ],
    ignore_index=True,
)

demo_df = demo_df[
    REQUIRED_COLUMNS
]

demo_df.to_csv(
    OUTPUT_FILE,
    index=False,
)

print(
    f"Demo created with {len(demo_df)} transactions."
)