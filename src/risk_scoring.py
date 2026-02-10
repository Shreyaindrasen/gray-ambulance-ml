import pandas as pd
import numpy as np
import os

INPUT_PATH = "../data/processed/patient_01_anomalies.csv"
OUTPUT_PATH = "../data/processed/patient_01_risk.csv"

MAX_Z = 4.0
ALERT_THRESHOLD = 70
CONFIDENCE_THRESHOLD = 0.6
PERSISTENCE = 10


def compute_risk(df):
    df = df.copy()

    df["norm_anomaly"] = np.clip(df["anomaly_score"] / MAX_Z, 0, 1)

    df["risk_score"] = 100 * df["norm_anomaly"]

    valid_signals = df[["HR", "SpO2", "SBP"]].notna().mean(axis=1)
    df["confidence"] = valid_signals

    sustained_risk = (
        df["risk_score"]
        .rolling(PERSISTENCE)
        .mean()
        > ALERT_THRESHOLD
    )

    df["alert"] = (
        sustained_risk &
        (df["confidence"] > CONFIDENCE_THRESHOLD)
    ).astype(int)

    return df


if __name__ == "__main__":
    df = pd.read_csv(INPUT_PATH)

    df = compute_risk(df)

    os.makedirs("../data/processed", exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    print(f"Risk scoring complete. Saved to {OUTPUT_PATH}")
