# 🏠 House Price Prediction — Machine Learning

A machine learning project by [Shakil Khan](https://github.com/holleshakilkhan-bit) that predicts house prices in Bangladesh using **Python and scikit-learn**.

## ✨ What it does

- Loads a dataset of 500 houses (size, bedrooms, bathrooms, age, location score)
- Splits data into training (80%) and testing (20%) sets
- Trains a **Linear Regression** model
- Evaluates with R² score, MAE and RMSE
- Saves the trained model (`model.pkl`) for future predictions
- Generates an Actual vs Predicted chart

## 📈 Model Performance

| Metric | Value |
|---|---|
| R² Score | **0.996** |
| MAE | 197,187 BDT |
| RMSE | 227,095 BDT |
| Train / Test | 400 / 100 |

![Actual vs Predicted](actual_vs_predicted.png)

## 🚀 How to run

```bash
git clone https://github.com/holleshakilkhan-bit/house-price-prediction-ml.git
cd house-price-prediction-ml
pip install -r requirements.txt
python train_model.py   # Train the model
python predict.py       # Predict a house price
```

## 📁 Project Structure

```
house-price-prediction-ml/
├── train_model.py            # Train + evaluate the model
├── predict.py                # Predict with the trained model
├── house_data.csv            # Dataset (500 houses)
├── model.pkl                 # Trained model
├── metrics.json              # Evaluation metrics
├── actual_vs_predicted.png   # Result chart
└── requirements.txt
```

## 🛠️ Tech Stack

- Python
- scikit-learn — Linear Regression, train/test split, metrics
- pandas — data handling
- matplotlib — visualization

---

<p align="center">Made with ❤️ by <a href="https://github.com/holleshakilkhan-bit">Shakil Khan</a> · Jessore, Bangladesh 🇧🇩</p>
