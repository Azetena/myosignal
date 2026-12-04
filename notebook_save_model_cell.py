# Run this cell AFTER Parts 1–6 have completed successfully.
# It exports the exact trained model and the feature/channel metadata used by the notebook.
import joblib

joblib.dump(
    {
        "model": trainer_model,
        "gestures": GESTURES,
        "sensors": sensors,
    },
    "myosignal_model.joblib",
)

print("Exported myosignal_model.joblib")
