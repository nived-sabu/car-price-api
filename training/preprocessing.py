import numpy as np
import pandas as pd

def clean_data(df):
    df = df.copy()

    # Brand extraction
    df["Brand"] = df["Name"].apply(lambda x: x.split()[0])

    # Drop unused columns
    df.drop(
        ["Unnamed: 0", "Name", "New_Price"],
        axis=1,
        inplace=True,
        errors="ignore"
    )

    # Clean numeric columns safely
    for col in ["Mileage", "Engine", "Power"]:
        df[col] = (
            df[col]
            .astype(str)
            .str.replace("km/kg", "", regex=False)
            .str.replace("kmpl", "", regex=False)
            .str.replace("CC", "", regex=False)
            .str.replace("bhp", "", regex=False)
            .str.strip()              # 🔥 THIS FIXES YOUR ERROR
            .replace("null", np.nan)
        )

        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Replace invalid zeros
    df.loc[df["Mileage"] == 0, "Mileage"] = np.nan
    df.loc[df["Engine"] == 0, "Engine"] = np.nan
    df.loc[df["Power"] == 0, "Power"] = np.nan

    # Fill missing values
    df["Mileage"].fillna(df["Mileage"].mean(), inplace=True)
    df["Engine"].fillna(df["Engine"].mean(), inplace=True)
    df["Power"].fillna(df["Power"].mean(), inplace=True)
    df["Seats"].fillna(df["Seats"].mode()[0], inplace=True)

    return df
