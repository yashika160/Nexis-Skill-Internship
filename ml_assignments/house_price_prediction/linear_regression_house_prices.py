from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "train.csv"
OUTPUT_DIR = BASE_DIR / "outputs"


def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Kaggle dataset not found. Download train.csv from the Kaggle "
            "House Prices competition and place it in "
            f"{DATA_PATH.parent}"
        )

    data = pd.read_csv(DATA_PATH)
    if "SalePrice" not in data.columns:
        raise ValueError("The dataset must contain the SalePrice target column.")
    return data


def build_model(X):
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessing = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            ("regression", LinearRegression()),
        ]
    )
    return model


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    data = load_data()
    y = data["SalePrice"]
    X = data.drop(columns=["SalePrice"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = build_model(X_train)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    r2 = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))

    print("HOUSE PRICE PREDICTION - LINEAR REGRESSION")
    print("-------------------------------------------")
    print(f"Training rows: {len(X_train)}")
    print(f"Testing rows:  {len(X_test)}")
    print(f"R² Score:      {r2:.4f}")
    print(f"MAE:           {mae:,.2f}")
    print(f"RMSE:          {rmse:,.2f}")

    results = pd.DataFrame(
        {"Actual Price": y_test.to_numpy(), "Predicted Price": predictions}
    )
    results.to_csv(OUTPUT_DIR / "predictions.csv", index=False)

    lower = min(y_test.min(), predictions.min())
    upper = max(y_test.max(), predictions.max())

    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, predictions, alpha=0.65)
    plt.plot([lower, upper], [lower, upper], linestyle="--")
    plt.xlabel("Actual House Price")
    plt.ylabel("Predicted House Price")
    plt.title("Actual vs Predicted House Prices")
    plt.tight_layout()
    plot_path = OUTPUT_DIR / "predicted_vs_actual.png"
    plt.savefig(plot_path, dpi=300)
    plt.close()

    print(f"\nPredictions saved to: {OUTPUT_DIR / 'predictions.csv'}")
    print(f"Plot saved to:        {plot_path}")


if __name__ == "__main__":
    main()
