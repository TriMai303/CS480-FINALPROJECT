# Credit Default Risk Assessor (CS 480 Final Project)
**Team:** Tri Mai & Amav Prasee  
**Course:** CS 480 Artificial Intelligence (Fall 2026)
## Overview
This project trains and evaluates a Logistic Regression classifier on a public credit card default dataset containing 30,000 records and 19 selected financial and repayment features.
Rather than relying only on accuracy, the project compares classification thresholds (`0.30`, `0.50`, and `0.70`) to examine the trade-off between:
- **False Negatives (FN):** Defaulting customers incorrectly classified as low risk.
- **False Positives (FP):** Non-defaulting customers incorrectly classified as high risk.
A majority-class `DummyClassifier` is used as a baseline. The project also includes coefficient analysis and an interactive customer risk assessment tool.

## Dataset
- Source: [UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)
- Records: 30,000
- Selected features: 19
- Target: `default.payment.next.month`
- Classes: `0` = No Default, `1` = Default
- Train/Validation/Test split: 60/20/20
- Random state: `42`
Customer IDs and demographic features are excluded. The dataset is included in `data/credit_default.csv`.

## Project Structure
```text
CS480-FINALPROJECT/
├── data/
│   └── credit_default.csv
├── models/
│   └── credit_default_model.joblib
├── outputs/
├── train_model.py
├── evaluate_model.py
├── predict_customer.py
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

- `train_model.py` — Loads and preprocesses the dataset, creates a stratified 60/20/20 split, trains a pipeline (`SimpleImputer` → `StandardScaler` → `LogisticRegression`) and a `DummyClassifier` baseline, and exports predictions and model coefficients.
- `evaluate_model.py` — Evaluates saved predictions, calculates performance metrics, compares classification thresholds, and generates ROC curves, confusion matrices, and evaluation summaries.
- `predict_customer.py` — Loads the trained model and evaluates three hypothetical customer profiles using a user-selected threshold.
- `main.py` — Provides a single terminal menu for training, evaluation, and customer assessment.
- `models/` — Stores the trained model.
- `outputs/` — Stores predictions, graphs, and experimental results.

## System Requirements
Developed and tested on Windows using Python 3.14.4.
| Package | Version |
|---|---|
| pandas | 3.1.2 |
| numpy | 2.5.5 |
| scikit-learn | 1.10.0 |
| matplotlib | 3.11.2 |
| joblib | 1.6.0 |

No GPU, database, paid API, or external credentials are required.

## Setup
Clone the repository:
```bash
git clone https://github.com/TriMai303/CS480-FINALPROJECT.git
cd CS480-FINALPROJECT
```

Alternatively, extract the submitted ZIP file and open the source code folder.
Create a virtual environment:
```bash
python -m venv .venv
```

Activate the environment (Windows PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

For macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Make sure the dataset is located at `data/credit_default.csv`.

## Usage
Run the main program:

```bash
python main.py
```

The following menu will appear:

```text
1. Train model
2. Evaluate model
3. Assess a sample customer
4. Run complete analysis
5. Exit
```

For the first run, select option `4` to train and evaluate the model. Select option `3` to access the customer assessment tool.

The scripts can also be executed independently in the following order:

```bash
python train_model.py
python evaluate_model.py
python predict_customer.py
```

The training script must be executed first if the saved model or prediction files are missing.

## Generated Outputs
### Training

- `models/credit_default_model.joblib`
- `outputs/model_coefficients.csv`
- `outputs/model_coefficients.png`
- `outputs/validation_predictions.csv`
- `outputs/test_predictions.csv`
- `outputs/training_summary.txt`

### Evaluation
- `outputs/evaluation_summary.txt`
- `outputs/threshold_comparison.csv`
- `outputs/threshold_comparison.png`
- `outputs/confusion_matrices.png`
- `outputs/roc_curve.png`

## Results
| Metric | Result |
|---|---:|
| Training Accuracy | 81.31% |
| Validation Accuracy (0.50) | 81.23% |
| Test Accuracy (0.50) | 81.05% |
| Baseline Test Accuracy | 77.88% |
| Validation ROC-AUC | 0.7190 |
| Test ROC-AUC | 0.7080 |

### Test Set Threshold Comparison
| Threshold | Accuracy | Precision | Recall | F1-score | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| 0.30 | 0.7988 | 0.5569 | 0.4424 | 0.4931 | 467 | 740 |
| 0.50 | 0.8105 | 0.6979 | 0.2524 | 0.3708 | 145 | 992 |
| 0.70 | 0.7867 | 0.7527 | 0.0528 | 0.0986 | 23 | 1257 |

Threshold `0.30` was selected because it achieved the highest validation F1-score among the three tested thresholds.
Lowering the threshold improves default detection but also increases false positives.

## Testing and Reproducibility
Run the training and evaluation scripts to reproduce the results. Compare the generated outputs with `training_summary.txt` and `evaluation_summary.txt`.
The fixed random state (`42`) ensures consistent dataset splitting.
To test the customer assessment tool:

1. Run `python predict_customer.py`.
2. Select Customer `2` (Occasional late payer).
3. Enter threshold `0.30`.
4. Repeat using threshold `0.50`.
5. Select `4` to exit.

Expected results:

| Threshold | Default Probability | Classification |
|---|---:|---|
| 0.30 | 35.83% | High Risk |
| 0.50 | 35.83% | Low Risk |

The predicted probability remains unchanged because the threshold only affects the final classification.
If the saved model cannot be loaded due to package-version differences, rerun `train_model.py` to regenerate it. Only load Joblib files from trusted sources.

## Limitations
- The dataset represents historical credit card customers in Taiwan in 2005.
- Class imbalance affects the model's ability to identify defaulting customers.
- Excluding demographic features does not guarantee fairness.
- Customer profiles are hypothetical.
- The project is an educational prototype and is not intended for actual lending decisions.

## Team Contributions
- **Tri Mai:** Dataset preparation, preprocessing, Logistic Regression training, baseline implementation, coefficient analysis, model serialization, customer assessment, and program integration.
- **Amav Prasee:** Model evaluation, baseline comparison, ROC analysis, confusion matrices, threshold comparison, visualization, and result interpretation.

## References

- [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)
- [Scikit-learn Documentation](https://scikit-learn.org/)
- [Pandas Documentation](https://pandas.pydata.org/)
- [NumPy Documentation](https://numpy.org/)
- [Matplotlib Documentation](https://matplotlib.org/)
- [Joblib Documentation](https://joblib.readthedocs.io/)
