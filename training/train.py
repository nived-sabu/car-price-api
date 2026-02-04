import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LinearRegression
from preprocessing import clean_data

# load data 
df=pd.read_csv("C:/Users/NRIPAN SABU/Desktop/DATA SCIENCE/car-price-api/train-data.csv")
df=clean_data(df)

X = df.drop("Price", axis=1)
y = df["Price"]


categorical_cols= [
        "Location", "Fuel_Type", "Transmission", "Owner_Type", "Brand"
]

numerical_cols= [
        col for col in X.columns if col not in categorical_cols
]

preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
    ("num", "passthrough", numerical_cols)
])

pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("model", LinearRegression())
])

pipeline.fit(X, y)

joblib.dump(pipeline, "C:/Users/NRIPAN SABU/Desktop/DATA SCIENCE/car-price-api/model/car_price_model.joblib")

print("✅ Car price model trained and saved")