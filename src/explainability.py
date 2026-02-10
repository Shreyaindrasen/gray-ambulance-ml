import pandas as pd
import matplotlib.pyplot as plt

INPUT_PATH = "../data/processed/patient_01_risk.csv"
OUTPUT_DIR = "../data/processed"


def plot_vitals_and_alerts(df):
    fig, axs = plt.subplots(4, 1, figsize=(12, 10), sharex=True)

    axs[0].plot(df["timestamp"], df["HR"])
    axs[0].set_ylabel("HR")

    axs[1].plot(df["timestamp"], df["SpO2"])
    axs[1].set_ylabel("SpO₂")

    axs[2].plot(df["timestamp"], df["SBP"])
    axs[2].set_ylabel("SBP")

    axs[3].plot(df["timestamp"], df["risk_score"], label="Risk Score")
    axs[3].axhline(70, color="r", linestyle="--", label="Alert Threshold")
    axs[3].set_ylabel("Risk")
    axs[3].legend()

    alert_times = df[df["alert"] == 1]["timestamp"]
    for ax in axs:
        ax.vlines(alert_times, ymin=ax.get_ylim()[0], ymax=ax.get_ylim()[1],
                  color="red", alpha=0.2)

    axs[3].set_xlabel("Time (s)")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/explainability_timeline.png")
    print("Saved explainability_timeline.png")


if __name__ == "__main__":
    df = pd.read_csv(INPUT_PATH)
    plot_vitals_and_alerts(df)
