from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np

app = FastAPI(title="Smart Ambulance Risk API")

WINDOW = 30
hr_buffer = []
spo2_buffer = []
sbp_buffer = []

class VitalInput(BaseModel):
    HR: float
    SpO2: float
    SBP: float
    DBP: float


class PredictionOutput(BaseModel):
    anomaly: bool
    risk_score: float
    confidence: float

def update_buffer(buffer, value):
    buffer.append(value)
    if len(buffer) > WINDOW:
        buffer.pop(0)
    return buffer


def compute_risk(hr, spo2, sbp):
    hr_risk = min(abs(hr - 80) / 40, 1.0)
    spo2_risk = min(abs(98 - spo2) / 10, 1.0)
    sbp_risk = min(abs(120 - sbp) / 40, 1.0)

    risk = 100 * (0.3 * hr_risk + 0.4 * spo2_risk + 0.3 * sbp_risk)
    return risk

@app.post("/predict", response_model=PredictionOutput)
def predict(vitals: VitalInput):
    global hr_buffer, spo2_buffer, sbp_buffer

    hr_buffer = update_buffer(hr_buffer, vitals.HR)
    spo2_buffer = update_buffer(spo2_buffer, vitals.SpO2)
    sbp_buffer = update_buffer(sbp_buffer, vitals.SBP)

    risk_score = compute_risk(vitals.HR, vitals.SpO2, vitals.SBP)

    anomaly = risk_score > 70

    confidence = min(len(hr_buffer) / WINDOW, 1.0)

    return PredictionOutput(
        anomaly=anomaly,
        risk_score=round(risk_score, 2),
        confidence=round(confidence, 2)
    )
