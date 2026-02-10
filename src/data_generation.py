import numpy as np
import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(BASE_DIR, "data", "raw")

DURATION_MINUTES = 50
SAMPLING_RATE = 1  
TOTAL_SECONDS = DURATION_MINUTES * 60

np.random.seed(42)

def generate_motion(t):
    base = np.random.normal(0.1, 0.05)
    if np.random.rand() < 0.02: 
        return base + np.random.uniform(0.8, 1.5)
    return base


def generate_hr(t, phase, motion):
    base_hr = {
        "normal": 75,
        "mild_distress": 95,
        "acute_distress": 125,
        "recovery": 90
    }[phase]

    hr = base_hr + np.random.normal(0, 3)

    if motion > 0.8:
        hr += np.random.uniform(10, 25)  

    return max(40, hr)


def generate_spo2(t, phase, motion):
    base_spo2 = {
        "normal": 98,
        "mild_distress": 95,
        "acute_distress": 90,
        "recovery": 94
    }[phase]

    spo2 = base_spo2 + np.random.normal(0, 0.5)

    if motion > 0.8:
        spo2 -= np.random.uniform(3, 8)  

    return np.clip(spo2, 80, 100)


def generate_bp(phase):
    if phase == "acute_distress":
        sbp = np.random.normal(100, 5)
        dbp = np.random.normal(65, 4)
    else:
        sbp = np.random.normal(120, 5)
        dbp = np.random.normal(80, 4)

    return sbp, dbp


def get_phase(t):
    if t < 15 * 60:
        return "normal"
    elif t < 30 * 60:
        return "mild_distress"
    elif t < 40 * 60:
        return "acute_distress"
    else:
        return "recovery"


def generate_patient(patient_id=1):
    records = []

    for t in range(TOTAL_SECONDS):
        phase = get_phase(t)
        motion = generate_motion(t)

        hr = generate_hr(t, phase, motion)
        spo2 = generate_spo2(t, phase, motion)
        sbp, dbp = generate_bp(phase)

        if np.random.rand() < 0.005:
            spo2 = np.nan

        records.append([
            t, hr, spo2, sbp, dbp, motion, phase
        ])

    df = pd.DataFrame(
        records,
        columns=["timestamp", "HR", "SpO2", "SBP", "DBP", "motion", "phase"]
    )

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_path = os.path.join(OUTPUT_DIR, f"patient_{patient_id:02d}.csv")
    df.to_csv(output_path, index=False)

    print(f"Saved synthetic data to {output_path}")


if __name__ == "__main__":
    for pid in range(1, 6):
        generate_patient(patient_id=pid)

    
