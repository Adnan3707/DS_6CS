# %%
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
# %%
df = pd.read_csv(r'C:\Interview Process\DS_6CS\Data Science for Business Package\1. Human Resources Data\Human_Resources.csv')

import json

print(json.dumps(df.head(3).to_dict(orient='records'), indent=4, default=str))

# %%
print(df["Attrition"].value_counts())
print(df["Attrition"].isna().sum())
# %%
from sklearn.model_selection import train_test_split
y = df["Attrition"]
X = df.drop("Attrition",axis=1)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# %%
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

numeric_columns = X_train.select_dtypes(include="number").columns
categorical_columns = X_train.select_dtypes(exclude="number").columns

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", StandardScaler(), numeric_columns),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_columns),
    ]
)

X_train_scaled = preprocessor.fit_transform(X_train)
X_test_scaled = preprocessor.transform(X_test)

from imblearn.over_sampling import SMOTE

smote = SMOTE(random_state=42)

X_resampled, y_resampled = smote.fit_resample(
    X_train_scaled, y_train
)

print("Before SMOTE")
print(y_train.value_counts())

print("After SMOTE")
print(y_resampled.value_counts())
# %%
