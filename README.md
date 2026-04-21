# AI-Based Used Car Price Estimator

This project is a complete starter implementation of your **AI-Based Used Car Value Estimator System**.
It matches the proposal requirements: preprocessing, regression model training, evaluation, and a Flask web interface.

## Features
- Predicts used car prices from:
  - brand
  - model
  - year
  - mileage
  - fuel type
  - transmission
  - engine size
  - condition
- Uses **Random Forest Regressor**
- Includes:
  - data preprocessing
  - model training
  - evaluation metrics (MAE, MSE, R²)
  - Flask frontend
  - prediction history saved to CSV

## Project Structure
```text
used_car_price_estimator/
│
├── app.py
├── train_model.py
├── preprocess.py
├── requirements.txt
├── README.md
│
├── data/
│   ├── used_cars_sample.csv
│   └── prediction_history.csv   (created automatically)
│
├── model/
│   └── car_price_pipeline.pkl   (created after training)
│
└── templates/
    └── index.html
```

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the model
```bash
python train_model.py
```

### 3. Run the web app
```bash
python app.py
```

### 4. Open in browser
```text
http://127.0.0.1:5000
```

## Dataset
A small sample dataset is included so the project runs immediately.
For better results, replace `data/used_cars_sample.csv` with a real Kaggle used car dataset and keep the same column names.

## Expected Columns
- brand
- model
- year
- mileage
- fuel_type
- transmission
- engine_size
- condition
- price

## Notes
- This is a university project starter, so the code is kept clean and understandable.
- You can improve it later by adding:
  - model comparison
  - feature importance chart
  - price range prediction
  - MySQL storage
  - deployed web app

## Proposal Alignment
This code was built to match the proposal requirements for:
- machine learning regression
- intelligent preprocessing
- automated estimation workflow
- evaluation through MAE, MSE, and R²
- user interaction through a simple interface
