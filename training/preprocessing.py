import numpy as np
import pandas as pd

def clean_data(df):
    df = df.copy()

    # ----------------------------
    # Brand extraction (SAFE)
    # ----------------------------
    if "Name" in df.columns:
        df["Brand"] = df["Name"].astype(str).apply(lambda x: x.split()[0])
    else:
        df["Brand"] = "Unknown"   # API default

    # ----------------------------
    # Drop unused columns safely
    # ----------------------------
    df = df.drop(
        columns=["Unnamed: 0", "Name", "New_Price"],
        errors="ignore"
    )

    # ----------------------------
    # Clean numeric columns
    # ----------------------------
    numeric_cols = ["Mileage", "Engine", "Power"]

    for col in numeric_cols:
        if col in df.columns:
            df[col] = (
                df[col]
                .astype(str)
                .str.replace("km/kg", "", regex=False)
                .str.replace("kmpl", "", regex=False)
                .str.replace("CC", "", regex=False)
                .str.replace("bhp", "", regex=False)
                .str.strip()
                .replace("null", np.nan)
            )

            df[col] = pd.to_numeric(df[col], errors="coerce")

            # Replace invalid zeros
            df.loc[df[col] == 0, col] = np.nan

    # ----------------------------
    # Fill missing values (SAFE)
    # ----------------------------
    if "Mileage" in df.columns:
        df["Mileage"] = df["Mileage"].fillna(df["Mileage"].mean())

    if "Engine" in df.columns:
        df["Engine"] = df["Engine"].fillna(df["Engine"].mean())

    if "Power" in df.columns:
        df["Power"] = df["Power"].fillna(df["Power"].mean())

    if "Seats" in df.columns:
        df["Seats"] = df["Seats"].fillna(df["Seats"].mode()[0])

    return df
