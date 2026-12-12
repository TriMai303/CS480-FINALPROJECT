
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import joblib

from matplotlib.patches import Patch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "data" / "credit_default.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"

RANDOM_STATE = 42
TARGET = "default.payment.next.month"

#Select financial and repayment features.
#Customer ID and demographic features are excluded.
FEATURES = [
    "LIMIT_BAL",
    # Repayment status
    "PAY_0", "PAY_2", "PAY_3",
    "PAY_4", "PAY_5", "PAY_6",
    # Monthly bill amounts
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3",
    "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
    # Monthly payment amounts
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3",
    "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"
]

# 1. DATA LOADING AND PREPROCESSING
def load_data():
    """Load and inspect the credit default dataset."""
    data = pd.read_csv(DATA_FILE)
    print("\n" + "=" * 50)
    print("DATASET SUMMARY")
    print("=" * 50)

    print("Dataset shape:", data.shape)

    print("\nColumn names:")
    print(data.columns.tolist())

    print("\nFirst five rows:")
    print(data.head())

    print("\nMissing values:")
    print(data.isna().sum())
    return data

def prepare_data(data):
    """Select input features and prepare the target variable."""
    required_columns = FEATURES + [TARGET]

    missing_columns = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
    #Separate input features and target labels.
    X = data[FEATURES].copy()
    y = data[TARGET].copy()

    #Convert values to numerical data.
    X = X.apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(y, errors="coerce")

    #Keep records with valid binary target labels.
    valid_rows = y.isin([0, 1])

    X = X.loc[valid_rows]
    y = y.loc[valid_rows].astype(int)

    print("\nFEATURE AND TARGET SUMMARY")
    print("X shape:", X.shape)
    print("y shape:", y.shape)

    print("\nClass counts:")
    print(y.value_counts().sort_index())

    print("\nClass proportions:")
    print(y.value_counts(normalize=True).sort_index())
    return X, y

def split_data(X, y):
    """Split the dataset into 60% training, 20% validation,
    and 20% testing data.
    """
    # Reserve 20% of the dataset for final testing.
    X_temp, X_test, y_temp, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )
    # Split the remaining 80% into training and validation data.
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp,
        y_temp,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=y_temp
    )

    print("\nDATA SPLIT")
    print("Training size:", len(X_train))
    print("Validation size:", len(X_val))
    print("Testing size:", len(X_test))
    return X_train, X_val, X_test, y_train, y_val, y_test

# 2. LOGISTIC REGRESSION MODEL
def make_model():
    """Create a preprocessing and Logistic Regression pipeline."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("logistic", LogisticRegression(max_iter=1000))
    ])

def train_logistic_model(X_train, y_train):
    """Train Logistic Regression using only the training data."""
    model = make_model()

    print("\nTRAINING LOGISTIC REGRESSION...")

    model.fit(X_train, y_train)

    print("Model training completed.")

    return model

def check_model(model, X_train, y_train, X_val, y_val):
    """Check training and validation accuracy."""
    train_pred = model.predict(X_train)
    val_pred = model.predict(X_val)

    train_accuracy = accuracy_score(y_train, train_pred)
    val_accuracy = accuracy_score(y_val, val_pred)

    iterations = model.named_steps["logistic"].n_iter_[0]

    print("\nMODEL SUMMARY")
    print(f"Training accuracy: {train_accuracy:.4f}")
    print(f"Validation accuracy: {val_accuracy:.4f}")
    print(f"Training iterations: {iterations}")

    return train_accuracy, val_accuracy

def generate_predictions(model, X, y):
    """Generate default probabilities and binary predictions."""
    # Class 1 represents credit default.
    probabilities = model.predict_proba(X)[:, 1]
    # Use 0.50 as the initial classification threshold.
    predictions = (probabilities >= 0.50).astype(int)

    results = pd.DataFrame({
        "sample_index": X.index.to_numpy(),
        "actual": y.to_numpy(),
        "default_probability": probabilities,
        "predicted": predictions
    })
    return results

# 3. MODEL COEFFICIENT ANALYSIS
def analyze_coefficients(model):
    """Extract the weights learned by Logistic Regression."""
    coefficients = model.named_steps["logistic"].coef_[0]

    weights = pd.DataFrame({
        "Feature": FEATURES,
        "Coefficient": coefficients
    })

    weights = weights.sort_values(
        "Coefficient",
        ascending=False
    )

    print("\nLEARNED MODEL COEFFICIENTS")
    print(weights.to_string(index=False))
    return weights

def plot_coefficients(weights):
    """Visualize positive and negative model coefficients."""
    OUTPUT_DIR.mkdir(exist_ok=True)

    plot_data = weights.sort_values("Coefficient")

    colors = [
        "tomato" if value > 0 else "steelblue"
        for value in plot_data["Coefficient"]
    ]

    plt.figure(figsize=(9, 8))

    plt.barh(
        plot_data["Feature"],
        plot_data["Coefficient"],
        color=colors
    )

    plt.axvline(0, color="black", linewidth=1)

    plt.xlabel("Coefficient of Standardized Feature")
    plt.ylabel("Financial Feature")
    plt.title("Factors Associated with Credit Default")

    plt.legend(handles=[
        Patch(color="tomato", label="Positive association"),
        Patch(color="steelblue", label="Negative association")
    ], loc="lower right")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "model_coefficients.png",
        dpi=180
    )

    plt.close()

    print("Coefficient graph saved.")

# 4. BASELINE MODEL
def train_baseline_model(X_train, y_train):
    """Train a majority-class baseline for comparison."""
    baseline = DummyClassifier(strategy="most_frequent")

    baseline.fit(X_train, y_train)

    print("\nBASELINE MODEL TRAINED")

    return baseline


# 5. SAVE MODEL AND RESULTS
def save_outputs(model, val_results, test_results):
    """Save the trained model and prediction results."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)

    val_results.to_csv(
        OUTPUT_DIR / "validation_predictions.csv",
        index=False
    )

    test_results.to_csv(
        OUTPUT_DIR / "test_predictions.csv",
        index=False
    )

    joblib.dump(
        model,
        MODEL_DIR / "credit_default_model.joblib"
    )

    print("\nOUTPUT FILES SAVED")
    print("Validation predictions saved.")
    print("Testing predictions saved.")
    print("Trained model saved.")

# 6. MAIN PROGRAM
def main():

    OUTPUT_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)

    # Step 1: Load and prepare the dataset.
    data = load_data()
    X, y = prepare_data(data)

    # Step 2: Split the dataset.
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

    # Step 3: Train Logistic Regression.
    model = train_logistic_model(X_train, y_train)

    # Step 4: Check initial model performance.
    train_accuracy, val_accuracy = check_model(
        model, X_train, y_train, X_val, y_val
    )

    # Step 5: Analyze and visualize model coefficients.
    weights = analyze_coefficients(model)
    plot_coefficients(weights)

    weights.to_csv(
        OUTPUT_DIR / "model_coefficients.csv",
        index=False
    )

    # Step 6: Generate Logistic Regression predictions.
    val_results = generate_predictions(model, X_val, y_val)
    test_results = generate_predictions(model, X_test, y_test)

    # Step 7: Train the majority-class baseline.
    baseline = train_baseline_model(X_train, y_train)

    # Step 8: Generate baseline predictions.
    baseline_val_results = generate_predictions(
        baseline, X_val, y_val
    )

    baseline_test_results = generate_predictions(
        baseline, X_test, y_test
    )

    # Step 9: Combine Logistic Regression and baseline results.
    for results, baseline_results in [
        (val_results, baseline_val_results),
        (test_results, baseline_test_results)
    ]:
        results["baseline_predicted"] = baseline_results["predicted"]
        results["baseline_probability"] = baseline_results["default_probability"]

    print("\nSAMPLE VALIDATION PREDICTIONS")
    print(val_results.head().to_string(index=False))

    # Step 10: Save the trained model and predictions.
    save_outputs(model, val_results, test_results)

    # Step 11: Save the training summary.
    summary = [
        "CREDIT DEFAULT RISK ASSESSOR",
        "Model: Logistic Regression",
        "Baseline: DummyClassifier",
        f"Random state: {RANDOM_STATE}",
        f"Dataset size: {len(X)}",
        f"Number of features: {X.shape[1]}",
        f"Training size: {len(X_train)}",
        f"Validation size: {len(X_val)}",
        f"Testing size: {len(X_test)}",
        f"Training accuracy: {train_accuracy:.4f}",
        f"Validation accuracy: {val_accuracy:.4f}",
        f"Features: {FEATURES}"
    ]

    (OUTPUT_DIR / "training_summary.txt").write_text(
        "\n".join(summary) + "\n",
        encoding="utf-8"
    )
    print("\nAll training tasks completed successfully.")

if __name__ == "__main__":
    main()