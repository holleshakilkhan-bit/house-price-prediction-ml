#!/usr/bin/env python3
"""Compare Linear Regression vs Random Forest — by Shakil Khan."""
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

df = pd.read_csv("house_data.csv")
X = df.drop(columns=["price_bdt"])
y = df["price_bdt"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

for name, model in [
    ("Linear Regression", LinearRegression()),
    ("Random Forest", RandomForestRegressor(n_estimators=200, random_state=42)),
]:
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    print(f"{name}: R2={r2_score(y_test, pred):.4f}  MAE={mean_absolute_error(y_test, pred):,.0f} BDT")
