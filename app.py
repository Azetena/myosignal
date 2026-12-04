from pathlib import Path
import os
import tempfile
import urllib.request

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
SITE_FILE = ROOT / "index.html"
SAMPLES_FILE = ROOT / "myosignal_test_samples.json"
LOCAL_MODEL = ROOT / "myosignal_model.joblib"

def get_model_path():
    # Prefer a local model file for local testing; otherwise download the release asset.
    if LOCAL_MODEL.exists():
        return LOCAL_MODEL

    model_url = os.environ.get("MODEL_URL")
    if not model_url:
        raise RuntimeError(
            "Set MODEL_URL to the direct download URL of myosignal_model.joblib "
            "in your hosting provider's environment variables."
        )

    target = Path(tempfile.gettempdir()) / "myosignal_model.joblib"
    if not target.exists() or target.stat().st_size == 0:
        request = urllib.request.Request(
            model_url,
            headers={"User-Agent": "MYOSIGNAL-deployment"}
        )
        with urllib.request.urlopen(request, timeout=180) as response, open(target, "wb") as output:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                output.write(chunk)
    return target

MODEL_PATH = get_model_path()
bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
gestures = bundle["gestures"]
sensors = bundle["sensors"]

if not SITE_FILE.exists():
    raise RuntimeError("index.html is missing.")

app = FastAPI(title="MYOSIGNAL", description="Eight-channel EMG gesture recognition demo")

class SignalInput(BaseModel):
    # Eight processed features, in channel1..channel8 order.
    signals: list[float] = Field(min_length=8, max_length=8)

@app.get("/", include_in_schema=False)
def homepage():
    return FileResponse(SITE_FILE)

@app.get("/myosignal_test_samples.json", include_in_schema=False)
def test_samples():
    if not SAMPLES_FILE.exists():
        raise HTTPException(status_code=404, detail="Test samples file is missing.")
    return FileResponse(SAMPLES_FILE, media_type="application/json")

@app.get("/health")
def health():
    return {"status": "online", "model": "RandomForestClassifier"}

@app.get("/meta")
def metadata():
    return {"channels": sensors, "gestures": list(gestures.values())}

@app.post("/predict")
def predict(payload: SignalInput):
    x = np.asarray(payload.signals, dtype=float).reshape(1, 8)
    if not np.isfinite(x).all():
        raise HTTPException(status_code=422, detail="All eight signal values must be finite.")

    predicted_class = int(model.predict(x)[0])
    probabilities = model.predict_proba(x)[0]
    class_ids = [int(class_id) for class_id in model.classes_]

    ranked = sorted(
        [
            {
                "gesture": gestures[int(class_id)],
                "class_id": int(class_id),
                "probability": round(float(probability) * 100, 2),
            }
            for class_id, probability in zip(class_ids, probabilities)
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
