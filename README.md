# Credit Default Risk Assessor (CS 480 Final Project)

Team: Tri Mai & Amav Prasee  
Course: CS 480 Artificial Intelligence (Fall 2026)

# Overview
This project trains and evaluates a Logistic Regression classifier on a public credit card default dataset (30,000 records, 19 financial and repayment features; customer ID and demographic columns are excluded). Rather than relying only on default accuracy, the project evaluates ROC-AUC and compares classification thresholds (`0.30`, `0.50`, and `0.70`) to examine the lending trade-off between:
- False Negatives (FN): Approving a risky borrower who defaults.
- False Positives (FP): Flagging or rejecting a reliable borrower who would repay.

# Project Structure
- `data/credit_default.csv` — Public credit-default dataset.
- `train_model.py` — Loads and cleans the dataset, creates a stratified 60/20/20 train/validation/test split (`random_state=42`), fits a `Pipeline` (`SimpleImputer` -> `StandardScaler` -> `LogisticRegression`) alongside a `DummyClassifier` baseline, saves the model and prediction CSVs, and plots standardized feature coefficients.
- `evaluate_model.py` — Evaluates the saved validation and test predictions without retraining, compares thresholds (`0.30`, `0.50`, `0.70`) against the majority-class baseline, generates ROC curve, confusion matrix, and threshold trade-off figures, and saves a full text summary.
- `predict_customer.py` — Interactive terminal demo that loads the trained model and evaluates three sample borrower profiles at a user-chosen threshold.
- `models/` — Saved serialized model (`credit_default_model.joblib`).
- `outputs/` — Saved predictions, summary reports, CSV tables, and figures.

# Setup
```bash
pip install -r requirements.txt