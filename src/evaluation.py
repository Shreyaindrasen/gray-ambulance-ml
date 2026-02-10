import pandas as pd
import numpy as np

INPUT_PATH = "../data/processed/patient_01_risk.csv"


def evaluate_alerts(df):
    df["ground_truth"] = (df["phase"] == "acute_distress").astype(int)

    TP = ((df["alert"] == 1) & (df["ground_truth"] == 1)).sum()
    FP = ((df["alert"] == 1) & (df["ground_truth"] == 0)).sum()
    FN = ((df["alert"] == 0) & (df["ground_truth"] == 1)).sum()

    precision = TP / (TP + FP + 1e-6)
    recall = TP / (TP + FN + 1e-6)

    false_alert_rate = FP / len(df) * 600  

    onset_time = df[df["ground_truth"] == 1]["timestamp"].min()
    alert_time = df[df["alert"] == 1]["timestamp"].min()

    latency = alert_time - onset_time if pd.notna(alert_time) else None

    return precision, recall, false_alert_rate, latency


if __name__ == "__main__":
    df = pd.read_csv(INPUT_PATH)

    precision, recall, far, latency = evaluate_alerts(df)

    print(f"Precision: {precision:.2f}")
    print(f"Recall: {recall:.2f}")
    print(f"False alert rate (per 10 min): {far:.2f}")
    print(f"Alert latency (seconds): {latency}")
