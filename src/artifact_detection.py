print("Artifact detection script started")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

INPUT_PATH = "../data/raw/patient_01.csv"
OUTPUT_PATH = "../data/processed/patient_01_cleaned.csv"

MOTION_THRESHOLD = 0.8
HR_SPIKE_THRESHOLD = 20
SPO2_DROP_THRESHOLD = 4
WINDOW = 5


def detect_artifacts(df):
    df = df.copy()
    df["artifact"] = 0

    spo2_diff = df["SpO2"].diff()
    motion_spo2_mask = (
        (df["motion"] > MOTION_THRESHOLD) &
        (spo2_diff < -SPO2_DROP_THRESHOLD)
    )
    df.loc[motion_spo2_mask, "artifact"] = 1
    df.loc[motion_spo2_mask, "SpO2"] = np.nan

    hr_diff = df["HR"].diff()
    hr_spike_mask = (
        (df["motion"] > MOTION_THRESHOLD) &
        (abs(hr_diff) > HR_SPIKE_THRESHOLD)
    )
    df.loc[hr_spike_mask, "artifact"] = 1
    df.loc[hr_spike_mask, "HR"] = np.nan

    df["HR"] = df["HR"].interpolate(limit=WINDOW)
    df["SpO2"] = df["SpO2"].interpolate(limit=WINDOW)

    return df


def plot_before_after(raw_df, clean_df):
    fig, axs = plt.subplots(3, 1, figsize=(12, 8), sharex=True)

    axs[0].plot(raw_df["timestamp"], raw_df["HR"], label="Raw HR", alpha=0.5)
    axs[0].plot(clean_df["timestamp"], clean_df["HR"], label="Cleaned HR")
    axs[0].set_ylabel("HR (bpm)")
    axs[0].legend()

    axs[1].plot(raw_df["timestamp"], raw_df["SpO2"], label="Raw SpO₂", alpha=0.5)
    axs[1].plot(clean_df["timestamp"], clean_df["SpO2"], label="Cleaned SpO₂")
    axs[1].set_ylabel("SpO₂ (%)")
    axs[1].legend()

    axs[2].plot(raw_df["timestamp"], raw_df["motion"], label="Motion")
    axs[2].set_ylabel("Motion")
    axs[2].set_xlabel("Time (s)")
    axs[2].legend()

    plt.tight_layout()
    plt.savefig("../data/processed/before_after_artifacts.png")
    print("Plot saved to data/processed/before_after_artifacts.png")


if __name__ == "__main__":
    raw_df = pd.read_csv(INPUT_PATH)
    clean_df = detect_artifacts(raw_df)

    os.makedirs("../data/processed", exist_ok=True)
    clean_df.to_csv(OUTPUT_PATH, index=False)

    plot_before_after(raw_df, clean_df)

    print(f"Cleaned data saved to {OUTPUT_PATH}")
