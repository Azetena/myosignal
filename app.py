from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

MODEL_FILE = Path(__file__).with_name("myosignal_model.joblib")

if not MODEL_FILE.exists():
    raise RuntimeError(
        "Missing myosignal_model.joblib. Run the model-export cell at the end "
        "of your notebook, then put the exported file beside app.py."
    )

bundle = joblib.load(MODEL_FILE)
model = bundle["model"]
gestures = bundle["gestures"]
sensors = bundle["sensors"]

app = FastAPI(title="MYOSIGNAL", description="Eight-channel EMG gesture prediction API")

# Local development: permits the website served from localhost to call this API.
# Before public deployment, replace '*' with your website's exact origin.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

class SignalInput(BaseModel):
    # Values must be eight features in channel1..channel8 order.
    # They must already use the same preprocessing and units as notebook X.
    signals: list[float] = Field(min_length=8, max_length=8)

@app.get("/")
def status():
    return {
        "status": "online",
        "model": "RandomForestClassifier",
        "channels": sensors,
        "gestures": list(gestures.values()),
    }

@app.post("/predict")
def predict(payload: SignalInput):
    x = np.asarray(payload.signals, dtype=float).reshape(1, 8)
    if not np.isfinite(x).all():
        raise HTTPException(status_code=422, detail="Signals must be finite numbers.")

    predicted_class = int(model.predict(x)[0])
    probabilities = model.predict_proba(x)[0]
    class_ids = [int(c) for c in model.classes_]

    # sklearn's predict_proba columns follow model.classes_ order.
    ranked = sorted(
        [
            {
                "gesture": gestures[int(class_id)],
                "class_id": int(class_id),
                "probability": round(float(prob) * 100, 2),
            }
            for class_id, prob in zip(class_ids, probabilities)
        ],
        key=lambda item: item["probability"],
        reverse=True,
    )

    confidence = next(
        item["probability"] for item in ranked
        if item["class_id"] == predicted_class
    )

    return {
        "gesture": gestures[predicted_class],
        "class_id": predicted_class,
        "confidence": confidence,
        "probabilities": ranked,
    }
