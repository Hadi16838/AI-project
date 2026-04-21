from __future__ import annotations

from datetime import datetime
from pathlib import Path
import csv

import joblib
import pandas as pd
from flask import Flask, render_template, request

from preprocess import validate_user_input

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "car_price_pipeline.pkl"
HISTORY_PATH = BASE_DIR / "data" / "prediction_history.csv"

app = Flask(__name__)


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model file not found. Please run 'python train_model.py' first."
        )
    return joblib.load(MODEL_PATH)


def save_prediction(record: dict) -> None:
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    file_exists = HISTORY_PATH.exists()

    with open(HISTORY_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "timestamp",
                "brand",
                "model",
                "year",
                "mileage",
                "fuel_type",
                "transmission",
                "engine_size",
                "condition",
                "predicted_price",
            ],
        )
        if not file_exists:
            writer.writeheader()
        writer.writerow(record)


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    error = None
    form_values = {}

    if request.method == "POST":
        form_values = request.form.to_dict()

        try:
            cleaned = validate_user_input(form_values)
            model = load_model()

            input_df = pd.DataFrame([cleaned])
            predicted_price = float(model.predict(input_df)[0])

            prediction = round(predicted_price, 2)

            save_prediction(
                {
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    **cleaned,
                    "predicted_price": prediction,
                }
            )

        except Exception as exc:
            error = str(exc)

    return render_template(
        "index.html",
        prediction=prediction,
        error=error,
        values=form_values,
    )


if __name__ == "__main__":
    app.run(debug=True)
