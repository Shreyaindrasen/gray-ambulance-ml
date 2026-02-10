print("Anomaly detection script started")

import pandas as pd
import numpy as np
import os

INPUT_PATH = "../data/processed/patient_01_cleaned.csv"
OUTPUT_PATH = "../data/processed/patient_01_anomalies.csv"

SHORT_WINDOW = 30
LONG_WINDOW = 180
Z_THRESHOLD = 2.5
PERSISTENCE = 10


def detect_anomalies(df):
    df = df.copy()
    df["anomaly_score"] = 0.0

    signals = ["HR", "SpO2", "SBP"]

    for sig in signals:
        short_mean = df[sig].rolling(SHORT_WINDOW).mean()
        long_mean = df[sig].rolling(LONG_WINDOW).mean()
        long_std = df[sig].rolling(LONG_WINDOW).std()

        z = (short_mean - long_mean) / (long_std + 1e-6)
        df["anomaly_score"] += np.abs(z)

    df["anomaly"] = (
        df["anomaly_score"]
        .rolling(PERSISTENCE)
        .mean()
        > Z_THRESHOLD
    ).astype(int)

    return df


if __name__ == "__main__":
    print("Loading cleaned data...")

    df = pd.read_csv(INPUT_PATH)
    print("Rows loaded:", len(df))

    df = detect_anomalies(df)

    os.makedirs("../data/processed", exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    print("Anomaly detection complete")
    print(f"Saved results to {OUTPUT_PATH}")
