import pandas as pd
import joblib

from train_model import FEATURES, MODEL_DIR

# SAMPLE CUSTOMER PROFILES
CUSTOMERS = {
    "1": {
        "name": "Consistent payer",
        "features": [
            200000,
            0, 0, 0, 0, 0, 0,
            30000, 28000, 27000,
            25000, 22000, 20000,
            15000, 12000, 10000,
            10000, 8000, 5000
        ]
    },
    "2": {
        "name": "Occasional late payer",
        "features": [
            80000,
            1, 0, 1, 0, 0, 0,
            55000, 50000, 48000,
            45000, 40000, 35000,
            3000, 2500, 3000,
            2000, 3000, 2000
        ]
    },
    "3": {
        "name": "Frequently delayed payer",
        "features": [
            30000,
            3, 2, 2, 1, 1, 0,
            28000, 27000, 26000,
            25000, 24000, 22000,
            500, 500, 1000,
            500, 1000, 500
        ]
    }
}

#LOAD TRAINED MODEL
def load_model():
    """Load the previously trained Logistic Regression model."""
    model_path = MODEL_DIR / "credit_default_model.joblib"

    if not model_path.exists():
        raise FileNotFoundError(
            "Train the model first using train_model.py."
        )

    model = joblib.load(model_path)

    print("\nTrained model loaded successfully.")

    return model

#CUSTOMER RISK ASSESSMENT
def assess_customer(model, customer, threshold):
    """Predict the default probability of a sample customer."""

    # Convert customer information into a DataFrame.
    customer_data = pd.DataFrame(
        [customer["features"]],
        columns=FEATURES
    )

    # Predict the probability of class 1 (default).
    probability = model.predict_proba(customer_data)[0, 1]

    # Classify the customer using the selected threshold.
    predicted_class = int(probability >= threshold)

    if predicted_class == 1:
        risk = "HIGH RISK"
    else:
        risk = "LOW RISK"

    print("\n" + "=" * 50)
    print("CUSTOMER RISK ASSESSMENT")
    print("=" * 50)

    print("Customer profile:", customer["name"])
    print(f"Estimated default probability: {probability:.2%}")
    print(f"Classification threshold: {threshold:.2f}")
    print("Predicted class:", predicted_class)
    print("Risk classification:", risk)
    print("\nEducational simulation only.")

#DISPLAY CUSTOMER INFORMATION
def display_customer(customer):
    """Display the sample customer's financial information."""

    data = pd.DataFrame(
        [customer["features"]],
        columns=FEATURES
    )

    print("\nCUSTOMER INFORMATION")
    print("-" * 50)

    print("Profile:", customer["name"])
    print(f"Credit limit: NT${data.iloc[0]['LIMIT_BAL']:,.0f}")

    print("\nRepayment status:")
    print(data[[
        "PAY_0", "PAY_2", "PAY_3",
        "PAY_4", "PAY_5", "PAY_6"
    ]].to_string(index=False))

    print("\nMonthly bill amounts (NT$):")
    print(data[[
        "BILL_AMT1", "BILL_AMT2", "BILL_AMT3",
        "BILL_AMT4", "BILL_AMT5", "BILL_AMT6"
    ]].to_string(index=False))

    print("\nMonthly payment amounts (NT$):")
    print(data[[
        "PAY_AMT1", "PAY_AMT2", "PAY_AMT3",
        "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"
    ]].to_string(index=False))

#MAIN PROGRAM
def main():
    try:
        model = load_model()
    except FileNotFoundError as error:
        print(error)
        return

    while True:
        print("\n" + "=" * 50)
        print("CREDIT DEFAULT RISK ASSESSOR")
        print("=" * 50)
        print("SELECT A SAMPLE CUSTOMER")
        for key, customer in CUSTOMERS.items():
            print(f"{key}. {customer['name']}")
        print("4. Exit")

        choice = input("\nSelect an option: ").strip()

        if choice == "4":
            print("Exiting customer assessment.")
            break
        if choice not in CUSTOMERS:
            print("Invalid customer selection.")
            continue
        customer = CUSTOMERS[choice]

        display_customer(customer)

        try:
            threshold = float(
                input("\nEnter classification threshold (0-1): ")
            )
        except ValueError:
            print("Please enter a valid number.")
            continue
        if not 0 <= threshold <= 1:
            print("Threshold must be between 0 and 1.")
            continue
        assess_customer(model, customer, threshold)

if __name__ == "__main__":
    main()