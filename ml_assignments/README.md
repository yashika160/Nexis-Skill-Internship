# Machine Learning Assignments

This repository contains two beginner-friendly supervised learning assignments:

1. **House Price Prediction** — Linear Regression on the Kaggle House Prices dataset.
2. **Titanic Survival Prediction** — Logistic Regression on the Titanic dataset.

## Requirements

Python 3.9+ is recommended.

```bash
pip install -r requirements.txt
```

## 1. House Price Prediction

Dataset: Kaggle **House Prices - Advanced Regression Techniques**.

Download `train.csv` from Kaggle and place it at:

`house_price_prediction/data/train.csv`

You can download it from the Kaggle competition page:
https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data

Run:

```bash
python house_price_prediction/linear_regression_house_prices.py
```

The script:
- loads the Kaggle training data,
- separates `SalePrice` as the target,
- selects numeric and categorical features,
- imputes missing values,
- one-hot encodes categorical features,
- trains a Linear Regression model,
- reports R², MAE, and RMSE on a held-out test split,
- saves a predicted-vs-actual scatter plot to `house_price_prediction/outputs/predicted_vs_actual.png`.

The same script completes both the Linear Regression housing assignment and the House Price Prediction mini-project.

## 2. Titanic Survival Prediction

The Titanic dataset is loaded from a public CSV URL in the script (no manual download required).

Run:

```bash
python titanic_survival/logistic_regression_titanic.py
```

The script:
- loads Titanic passenger data,
- uses selected passenger and ticket-related features,
- handles missing values and categorical columns,
- trains Logistic Regression,
- reports accuracy, precision, recall, F1-score, confusion matrix, and classification report.

## Notes

- The House Prices Kaggle competition's `test.csv` does not contain `SalePrice`, so it cannot be used to calculate R². This project evaluates on a train/validation split from `train.csv`.
- Model scores can vary slightly with library versions and random seeds.
- The scripts are intentionally written for readability and coursework demonstration.
