#!/usr/bin/env python3
"""Predict a house price using the trained model (model.pkl)."""
import pickle

import pandas as pd


def predict_price(size_sqft, bedrooms, bathrooms, age_years, location_score):
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
    sample = pd.DataFrame(
        [{
            "size_sqft": size_sqft,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "age_years": age_years,
            "location_score": location_score,
        }]
    )
    return model.predict(sample)[0]


if __name__ == "__main__":
    price = predict_price(
        size_sqft=1800, bedrooms=4, bathrooms=3, age_years=2, location_score=9
    )
    print(f"Predicted house price: {price:,.0f} BDT")
