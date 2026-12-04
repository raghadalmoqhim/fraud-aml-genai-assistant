from datetime import datetime
from pathlib import Path

import pandas as pd


LOG_FILE = Path("logs/inference_metrics.csv")


def log_inference_metrics(results_df):
    LOG_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    metrics = {
        "timestamp": datetime.now().isoformat(
            timespec="seconds"
        ),
        "total_transactions": len(results_df),
        "high_risk": int(
            (
                results_df["Risk Level"]
                == "HIGH"
            ).sum()
        ),
        "medium_risk": int(
            (
                results_df["Risk Level"]
                == "MEDIUM"
            ).sum()
        ),
        "requires_review": int(
            results_df[
                "Requires Review"
            ].sum()
        ),
        "avg_fraud_probability": round(
            results_df[
                "Fraud Probability"
            ].mean(),
            2
        ),
    }

    metrics_df = pd.DataFrame(
        [metrics]
    )

    metrics_df.to_csv(
        LOG_FILE,
        mode="a",
        header=not LOG_FILE.exists(),
        index=False,
    )