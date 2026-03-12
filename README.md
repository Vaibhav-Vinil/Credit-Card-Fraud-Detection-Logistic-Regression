# Credit Card Fraud Detection

This repository contains a simple demonstration of credit card fraud detection using a Logistic Regression model. It uses the popular "Credit Card Fraud Detection" dataset (originally from Kaggle) and shows basic steps of data exploration, handling class imbalance via under-sampling, training a model, and evaluating accuracy.

## Contents

- `Credit_Card_Fraud_Detection.ipynb` – Jupyter notebook with step-by-step data loading, preprocessing, model training, and evaluation.
- `creditcard.csv` – The raw dataset used in the notebook.

## Prerequisites

- Python 3.8+ (recommended)
- `pip` for installing dependencies

## Dependencies

The notebook uses the following Python libraries:

- `pandas`
- `numpy`
- `scikit-learn`
- `kagglehub` (for downloading the dataset programmatically)

You can install these dependencies with:

```bash
pip install pandas numpy scikit-learn kagglehub
```

## Running the Notebook

1. Open the workspace in VS Code.
2. Open `Credit_Card_Fraud_Detection.ipynb`.
3. Run the notebook cells in order.

### Notes on dataset loading

The notebook uses `kagglehub` to download the dataset and then reads it from the local cache path:

```python
credit_card_data = pd.read_csv('C:/Users/Vaibhav/.cache/kagglehub/datasets/mlg-ulb/creditcardfraud/versions/3/creditcard.csv')
```

If you prefer to load the local copy in the repository, update the path to:

```python
credit_card_data = pd.read_csv('creditcard.csv')
```

## What the Notebook Does

1. Imports required libraries.
2. Loads the dataset.
3. Explores data and checks for missing values.
4. Examines class imbalance (fraudulent vs normal transactions).
5. Creates an under-sampled dataset with a balanced distribution.
6. Splits data into features (`X`) and labels (`Y`).
7. Splits data into training and testing sets.
8. Trains a `LogisticRegression` model.
9. Evaluates accuracy on training and test sets.

## Next Steps (Optional)

- Improve evaluation: use precision/recall/F1 score and confusion matrix.
- Try other models (Random Forest, XGBoost, etc.).
- Use SMOTE or other resampling techniques instead of simple under-sampling.
- Add saving/loading of trained models.
