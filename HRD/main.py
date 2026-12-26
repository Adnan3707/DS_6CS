# %%
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
# %%
df = pd.read_csv(r'C:\Interview Process\DS_6CS\Data Science for Business Package\1. Human Resources Data\Human_Resources.csv')

import json

print(json.dumps(df.head(3).to_dict(orient='records'), indent=4, default=str))
# %%
df.shape
# %%
df["Attrition"] = df["Attrition"].apply(lambda x : 1 if x == 'Yes' else 0)
df["Over18"] = df["Over18"].apply(lambda x : 1 if x == 'Y' else 0)
df["OverTime"] =  df["OverTime"].apply(lambda x : 1 if x == 'Yes' else 0)
# %%
print(json.dumps(df.head(3).to_dict(orient='records'), indent=4, default=str))

# %%
import seaborn as sns

sns.heatmap(df.isnull(), cbar=False, cmap='gray_r')
plt.show()
# %%
df.hist(bins = 30, figsize = (20,20), color = 'r')
# %%
X_cat = df[['BusinessTravel', 'Department', 'EducationField', 'Gender', 'JobRole', 'MaritalStatus']]


# %%
from sklearn.preprocessing import OneHotEncoder
onehotencoder = OneHotEncoder()
X_cat_encoded = onehotencoder.fit_transform(X_cat).toarray()
X_cat = pd.DataFrame(
    X_cat_encoded,
    columns=onehotencoder.get_feature_names_out(X_cat.columns)
)
# %%
X_cat
# %%
# note that we dropped the target 'Atrittion'
X_numerical = df[['Age', 'DailyRate', 'DistanceFromHome',	'Education', 'EnvironmentSatisfaction', 'HourlyRate', 'JobInvolvement',	'JobLevel',	'JobSatisfaction',	'MonthlyIncome',	'MonthlyRate',	'NumCompaniesWorked',	'OverTime',	'PercentSalaryHike', 'PerformanceRating',	'RelationshipSatisfaction',	'StockOptionLevel',	'TotalWorkingYears'	,'TrainingTimesLastYear'	, 'WorkLifeBalance',	'YearsAtCompany'	,'YearsInCurrentRole', 'YearsSinceLastPromotion',	'YearsWithCurrManager']]
X_numerical
# %%
X_all = pd.concat([X_cat, X_numerical], axis = 1)
X_all
# %%
from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler()
X = scaler.fit_transform(X_all)
# %%
y = df['Attrition']
y
# %%
# Train Test Split

# %%
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.25)
# %%
X_train.shape
# %%
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

model = LogisticRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
# %%
from sklearn.metrics import confusion_matrix, classification_report

print("Accuracy {} %".format( 100 * accuracy_score(y_pred, y_test)))
# %%
cm = confusion_matrix(y_pred, y_test)
sns.heatmap(cm, annot=True)

# %%
print(classification_report(y_test, y_pred))
# %%
# Improving Model using balanced method
model = LogisticRegression(
    class_weight='balanced',
    max_iter=1000
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d')
# %%
# 4. Implement threshold tuning

from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split

X_tr, X_val, y_tr, y_val = train_test_split(
    X_train, y_train,
    test_size=0.2,
    stratify=y_train,
    random_state=42
)

model = LogisticRegression(
    class_weight='balanced',
    max_iter=1000
)

model.fit(X_tr, y_tr)

y_prob = model.predict_proba(X_val)[:, 1]

results = []

for threshold in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:

    y_pred = (y_prob > threshold).astype(int)

    results.append({
        'Threshold': threshold,
        'Precision': precision_score(y_val, y_pred, zero_division=0),
        'Recall': recall_score(y_val, y_pred),
        'F1': f1_score(y_val, y_pred)
    })

pd.DataFrame(results).round(2)
# %%
# 3. Evaluate the selected threshold
model = LogisticRegression(
    class_weight='balanced',
    max_iter=1000
)

model.fit(X_train, y_train)

y_prob = model.predict_proba(X_test)[:, 1]

y_pred = (y_prob > 0.7).astype(int)

print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d')
# %%
# 3. Implement SMOTE
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

smote = SMOTE(random_state=42)

X_resampled, y_resampled = smote.fit_resample(
    X_train, y_train
)

print("Before SMOTE:")
print(y_train.value_counts())

print("After SMOTE:")
print(y_resampled.value_counts())

model = LogisticRegression(max_iter=1000)

model.fit(X_resampled, y_resampled)

y_pred = model.predict(X_test)

print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d')
# %%
# Random Forest Classifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)

sns.heatmap(cm, annot=True, fmt='d')
# %%
# 3. Next step: Random Forest + SMOTE
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_resampled, y_resampled)

y_pred = model.predict(X_test)

print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)

sns.heatmap(cm, annot=True, fmt='d')
# %%
# 3. Implement XGBoost
from xgboost import XGBClassifier

model = XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    random_state=42,
    eval_metric='logloss'
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)

sns.heatmap(cm, annot=True, fmt='d')
# %%
# 2. Next step: XGBoost with class balancing
from xgboost import XGBClassifier

weight = (y_train == 0).sum() / (y_train == 1).sum()

model = XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    scale_pos_weight=weight,
    random_state=42,
    eval_metric='logloss'
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)

sns.heatmap(cm, annot=True, fmt='d')
# %%
# 4. Implement GridSearchCV
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold
)
from xgboost import XGBClassifier

categorical = [
    'BusinessTravel',
    'Department',
    'EducationField',
    'Gender',
    'JobRole',
    'MaritalStatus'
]

numerical = X_numerical.columns.tolist()

X_raw = df[categorical + numerical].copy()
y = df['Attrition']

# Include OverTime in categorical if it contains strings
if X_raw['OverTime'].dtype == 'object':
    categorical.append('OverTime')

preprocessor = ColumnTransformer(
    [
        ('cat', OneHotEncoder(handle_unknown='ignore'),
         categorical)
    ],
    remainder='passthrough'
)

pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('model', XGBClassifier(
        random_state=42,
        eval_metric='logloss'
    ))
])

param_grid = {
    'model__n_estimators': [100, 200],
    'model__max_depth': [2, 3, 5],
    'model__learning_rate': [0.01, 0.05, 0.1],
    'model__scale_pos_weight': [1, 3, 5]
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

grid = GridSearchCV(
    pipeline,
    param_grid,
    cv=cv,
    scoring='f1',
    n_jobs=-1,
    verbose=1
)

grid.fit(X_raw, y)

print("Best parameters:", grid.best_params_)
print("Best CV F1-score:", grid.best_score_)
# %%
grid.best_params_
grid.best_score_
# %%
# 3. GridSearchCV for Logistic Regression
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV

numerical = [
    col for col in X_raw.columns
    if col not in categorical
]

preprocessor_lr = ColumnTransformer([
    ('cat', OneHotEncoder(handle_unknown='ignore'), categorical),
    ('num', MinMaxScaler(), numerical)
])

pipeline_lr = Pipeline([
    ('preprocessor', preprocessor_lr),
    ('model', LogisticRegression(max_iter=2000))
])

param_grid_lr = {
    'model__C': [0.01, 0.1, 1, 10, 100],
    'model__class_weight': [
        None,
        'balanced',
        {0: 1, 1: 2},
        {0: 1, 1: 3},
        {0: 1, 1: 4}
    ]
}

grid_lr = GridSearchCV(
    pipeline_lr,
    param_grid_lr,
    cv=cv,
    scoring='f1',
    n_jobs=-1,
    verbose=1
)

grid_lr.fit(X_raw, y)

print("Best parameters:", grid_lr.best_params_)
print("Best CV F1-score:", grid_lr.best_score_)
# %%
# 3. Next step: Random Forest + GridSearchCV
from sklearn.ensemble import RandomForestClassifier

pipeline_rf = Pipeline([
    ('preprocessor', preprocessor),
    ('model', RandomForestClassifier(
        random_state=42
    ))
])

param_grid_rf = {
    'model__n_estimators': [100, 200],
    'model__max_depth': [3, 5, 10, None],
    'model__min_samples_leaf': [1, 3, 5],
    'model__class_weight': [
        None,
        'balanced',
        {0: 1, 1: 2},
        {0: 1, 1: 3}
    ]
}

grid_rf = GridSearchCV(
    pipeline_rf,
    param_grid_rf,
    cv=cv,
    scoring='f1',
    n_jobs=-1,
    verbose=1
)

grid_rf.fit(X_raw, y)

print("Best parameters:", grid_rf.best_params_)
print("Best CV F1-score:", grid_rf.best_score_)
# %%
# 4. Next step: Feature importance analysis
best_pipeline = grid_lr.best_estimator_

preprocessor = best_pipeline.named_steps['preprocessor']
model = best_pipeline.named_steps['model']

feature_names = preprocessor.get_feature_names_out()

coefficients = model.coef_[0]

importance = pd.DataFrame({
    'Feature': feature_names,
    'Coefficient': coefficients
})

importance['Importance'] = importance['Coefficient'].abs()

importance = importance.sort_values(
    'Importance',
    ascending=False
)

importance.head(20)
# %%
# 6. Next step: Check multicollinearity
plt.figure(figsize=(18, 12))

sns.heatmap(
    X_numerical.corr(),
    annot=True,
    fmt='.2f',
    cmap='coolwarm',
    center=0
)

plt.title('Feature Correlation Matrix')
plt.show()
# %%
# 4. Check VIF (Variance Inflation Factor)

from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant

X_vif = add_constant(X_numerical.astype(float))

vif = pd.DataFrame()

vif['Feature'] = X_vif.columns

vif['VIF'] = [
    variance_inflation_factor(X_vif.values, i)
    for i in range(X_vif.shape[1])
]

vif = vif[vif['Feature'] != 'const']

vif.sort_values('VIF', ascending=False)

# %%
# 5. Feature selection experiment
from sklearn.base import clone
from sklearn.model_selection import cross_val_score

drop_columns = [
    'JobLevel',
    'PerformanceRating',
    'YearsAtCompany'
]

X_reduced = X_raw.drop(columns=drop_columns)

numerical_reduced = [
    col for col in X_reduced.columns
    if col not in categorical
]

preprocessor_reduced = ColumnTransformer([
    ('cat', OneHotEncoder(handle_unknown='ignore'), categorical),
    ('num', MinMaxScaler(), numerical_reduced)
])

pipeline_reduced = Pipeline([
    ('preprocessor', preprocessor_reduced),
    ('model', clone(grid_lr.best_estimator_.named_steps['model']))
])

scores_reduced = cross_val_score(
    pipeline_reduced,
    X_reduced,
    y,
    cv=cv,
    scoring='f1'
)

scores_original = cross_val_score(
    grid_lr.best_estimator_,
    X_raw,
    y,
    cv=cv,
    scoring='f1'
)

print("Original features:", X_raw.shape[1])
print("Reduced features:", X_reduced.shape[1])

print("Original F1:", scores_original.mean())
print("Reduced F1:", scores_reduced.mean())
# %%
final_model = pipeline_reduced

final_model.fit(X_reduced, y)
# %%
sample = X_reduced.iloc[[0]]

prediction = final_model.predict(sample)

probability = final_model.predict_proba(sample)

print("Prediction:", prediction)
print("Probability:", probability)
# %%
print(df["Attrition"].value_counts())
print(df["Attrition"].isna().sum())
# %%
