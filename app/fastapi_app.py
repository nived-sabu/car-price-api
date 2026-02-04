from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib
import sys

sys.path.append("C:/Users/NRIPAN SABU/Desktop/DATA SCIENCE/car-price-api/training")
from preprocessing import clean_data

app=FastAPI(
    title="Car Price Prediction API",
    description="ML-powered API for real-time car price prediction",
    version="1.0.0"
)

model = joblib.load(
    "C:/Users/NRIPAN SABU/Desktop/DATA SCIENCE/car-price-api/model/car_price_model.joblib"
)


# ----------------------
# Request schema
# ----------------------

from pydantic import BaseModel

class CarInput(BaseModel):
    Name: str
    Location: str
    Fuel_Type: str
    Transmission: str
    Owner_Type: str
    Year: int
    Kilometers_Driven: int
    Mileage: float
    Engine: int
    Power: float
    Seats: int

# ----------------------
# Routes
# ----------------------
@app.get("/")
def health_check():
    return {"status": "API is running 🚗"}

@app.post("/predict")
def predict_price(car: CarInput):
    data = car.dict()
    df = pd.DataFrame([data])

    df = clean_data(df)
    prediction = model.predict(df)

    return {
        "predicted_price": round(float(prediction[0]), 2)
    }