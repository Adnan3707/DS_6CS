# Human Resources Attrition Analysis

This project analyzes employee attrition using the IBM Human Resources dataset. It explores the factors associated with employees leaving and compares several classification models to predict whether an employee is likely to leave.

## Project Files

- `main.py` - Python script containing the complete analysis and model experiments.
- `main.ipynb` - Jupyter notebook version of the same workflow.

The source data is located at:

```text
Data Science for Business Package/1. Human Resources Data/Human_Resources.csv
```

## Workflow

The project performs the following steps:

1. Loads and inspects the employee dataset.
2. Converts `Attrition`, `Over18`, and `OverTime` into numeric values.
3. Checks missing values and visualizes feature distributions.
4. Encodes categorical features with one-hot encoding.
5. Scales numerical features with `MinMaxScaler`.
6. Creates training and testing sets.
7. Evaluates baseline and tuned classification models.
8. Handles class imbalance with class weights and SMOTE.
9. Tunes model hyperparameters with `GridSearchCV`.
10. Examines feature importance, correlation, VIF, and feature selection.

## Models

The analysis compares:

- Logistic Regression
- Logistic Regression with class balancing
- Random Forest
- Random Forest with SMOTE
- XGBoost
- XGBoost with class balancing
- Logistic Regression, Random Forest, and XGBoost tuned with grid search

Model performance is reported with accuracy, precision, recall, F1-score, and confusion matrices.

## Requirements

The following Python packages are used:

- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- imbalanced-learn
- xgboost
- statsmodels

## Setup

Create and activate a virtual environment, then install the required packages:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn xgboost statsmodels jupyter
```

The scripts use an absolute path to the CSV file. Update this path in `main.py` if the project is moved or the data is stored elsewhere:

```python
pd.read_csv(r'C:\Interview Process\DS_6CS\Data Science for Business Package\1. Human Resources Data\Human_Resources.csv')
```

## Running the Project

To run the script:

```powershell
python main.py
```

To run the notebook:

```powershell
jupyter notebook main.ipynb
```
