#!/usr/bin/env python3
"""
House Price Prediction — Machine Learning project by Shakil Khan
------------------------------------------------------------------
Trains a Linear Regression model (scikit-learn) to predict house
prices from size, bedrooms, bathrooms, age and location score.
Saves evaluation metrics, a chart and the trained model.
"""
import json
import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

FEATURES = ["size_sqft", "bedrooms", "bathrooms", "age_years", "location_score"]
TARGET = "price_bdt"


def main():
    df = pd.read_csv("house_data.csv")
    X, y = df[FEATURES], df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    metrics = {
        "r2_score": round(r2_score(y_test, predictions), 4),
        "mae_bdt": round(mean_absolute_error(y_test, predictions), 2),
        "rmse_bdt": round(mean_squared_error(y_test, predictions) ** 0.5, 2),
        "train_size": len(X_train),
        "test_size": len(X_test),
    }
    print("Model performance:")
    for key, value in metrics.items():
        print(f"  {key}: {value}")

    with open("metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    plt.figure(figsize=(8, 6))
    plt.scatter(y_test / 1e5, predictions / 1e5, color="#2563eb", alpha=0.7)
    low = min(y_test.min(), predictions.min()) / 1e5
    high = max(y_test.max(), predictions.max()) / 1e5
    plt.plot([low, high], [low, high], color="#d4a017", linestyle="--", label="Perfect prediction")
    plt.xlabel("Actual price (lakh BDT)")
    plt.ylabel("Predicted price (lakh BDT)")
    plt.title("Actual vs Predicted House Price")
    plt.legend()
    plt.tight_layout()
    plt.savefig("actual_vs_predicted.png", dpi=150)
    plt.close()

    with open("model.pkl", "wb") as f:
        pickle.dump(model, f)

    sample = pd.DataFrame(
        [{"size_sqft": 1500, "bedrooms": 3, "bathrooms": 2,
          "age_years": 5, "location_score": 8}]
    )
    price = model.predict(sample)[0]
    print(f"\nSample house (1500 sqft, 3 bed, 2 bath): predicted price = {price:,.0f} BDT")
    print("Saved: metrics.json, actual_vs_predicted.png, model.pkl")


if __name__ == "__main__":
    main()
