from __future__ import annotations

import pandas as pd


FEATURE_COLUMNS = [
    "brand",
    "model",
    "year",
    "mileage",
    "fuel_type",
    "transmission",
    "engine_size",
    "condition",
]

TARGET_COLUMN = "price"

CATEGORICAL_COLUMNS = [
    "brand",
    "model",
    "fuel_type",
    "transmission",
    "condition",
]

NUMERICAL_COLUMNS = [
    "year",
    "mileage",
    "engine_size",
]


def load_dataset(csv_path: str) -> pd.DataFrame:
    """Load and lightly clean the dataset."""
    df = pd.read_csv(csv_path)
    df.columns = [col.strip().lower() for col in df.columns]

    missing_columns = set(FEATURE_COLUMNS + [TARGET_COLUMN]) - set(df.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_columns)}")

    df = df.drop_duplicates().copy()

    for col in NUMERICAL_COLUMNS + [TARGET_COLUMN]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["brand"] = df["brand"].astype(str).str.strip().str.title()
    df["model"] = df["model"].astype(str).str.strip().str.title()
    df["fuel_type"] = df["fuel_type"].astype(str).str.strip().str.title()
    df["transmission"] = df["transmission"].astype(str).str.strip().str.title()
    df["condition"] = df["condition"].astype(str).str.strip().str.title()

    df = df.dropna(subset=FEATURE_COLUMNS + [TARGET_COLUMN]).reset_index(drop=True)
    return df


def prepare_features_and_target(df: pd.DataFrame):
    """Return X and y."""
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()
    return X, y


def validate_user_input(form_data: dict) -> dict:
    """Validate and normalize input coming from Flask form."""
    required = FEATURE_COLUMNS
    missing = [field for field in required if field not in form_data or str(form_data[field]).strip() == ""]
    if missing:
        raise ValueError(f"Missing required fields: {', '.join(missing)}")

    cleaned = {
        "brand": str(form_data["brand"]).strip().title(),
        "model": str(form_data["model"]).strip().title(),
        "year": int(form_data["year"]),
        "mileage": float(form_data["mileage"]),
        "fuel_type": str(form_data["fuel_type"]).strip().title(),
        "transmission": str(form_data["transmission"]).strip().title(),
        "engine_size": float(form_data["engine_size"]),
        "condition": str(form_data["condition"]).strip().title(),
    }

    if cleaned["year"] < 1990 or cleaned["year"] > 2030:
        raise ValueError("Year must be between 1990 and 2030.")
    if cleaned["mileage"] < 0:
        raise ValueError("Mileage cannot be negative.")
    if cleaned["engine_size"] <= 0:
        raise ValueError("Engine size must be greater than 0.")

    return cleaned
