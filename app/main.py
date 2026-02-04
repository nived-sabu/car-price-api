from flask import Flask, request, jsonify
import pandas as pd
import joblib
import sys

sys.path.append("C:/Users/NRIPAN SABU/Desktop/DATA SCIENCE/car-price-api/training")
from preprocessing import clean_data

app = Flask(__name__)

model = joblib.load(
    "C:/Users/NRIPAN SABU/Desktop/DATA SCIENCE/car-price-api/model/car_price_model.joblib"
)

@app.route("/")
def home():
    return "Car Price Prediction API is running 🚗"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    df = pd.DataFrame([data])
    df = clean_data(df)
    prediction = model.predict(df)

    return jsonify({
        "predicted_price": round(float(prediction[0]), 2)
    })

if __name__ == "__main__":
    app.run(debug=True)
