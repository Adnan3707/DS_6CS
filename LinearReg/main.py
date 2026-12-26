# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv(r'C:\Interview Process\DS_6CS\LinearReg\House_Price.csv')


# %%
print(df.head(5).to_json(orient='records', indent=2))
# %%
df.describe()
# %%
missing_report = pd.DataFrame({
    'missing_count': df.isna().sum(),
    'missing_percent': df.isna().mean().mul(100)
})
print('\nMissing values by column:')
print(missing_report[missing_report['missing_count'] > 0]
      if missing_report['missing_count'].any()
      else 'No missing values detected.')

categorical_columns = df.select_dtypes(include=['object', 'category', 'bool']).columns
print('\nCategorical value distributions (potential imbalance at a 3:1 ratio):')
for column in categorical_columns:
    counts = df[column].value_counts(dropna=True)
    if counts.empty:
        print(f'\n{column}: no non-missing values')
        continue

    imbalance_ratio = counts.max() / counts.min()
    status = 'POTENTIALLY IMBALANCED' if imbalance_ratio >= 3 else 'no strong imbalance'
    distribution = pd.DataFrame({
        'count': counts,
        'percent': counts.div(counts.sum()).mul(100)
    })
    print(f'\n{column} (largest/smallest class ratio: {imbalance_ratio:.2f}:1, {status}):')
    print(distribution)

numeric_columns = df.select_dtypes(include='number').columns
q1 = df[numeric_columns].quantile(0.25)
q3 = df[numeric_columns].quantile(0.75)
iqr = q3 - q1
lower_bounds = q1 - 1.5 * iqr
upper_bounds = q3 + 1.5 * iqr
outlier_mask = df[numeric_columns].lt(lower_bounds) | df[numeric_columns].gt(upper_bounds)
outlier_report = pd.DataFrame({
    'outlier_count': outlier_mask.sum(),
    'outlier_percent': outlier_mask.mean().mul(100),
    'lower_bound': lower_bounds,
    'upper_bound': upper_bounds
})
print('\nPotential numeric outliers (1.5 x IQR rule):')
print(outlier_report)
print(f'Rows with at least one potential numeric outlier: {outlier_mask.any(axis=1).sum()}')

# %%
uv = np.percentile(df['n_hot_rooms'], 99)
# %%
df[(df['n_hot_rooms']>uv)]
# %%
df.loc[df['n_hot_rooms'] > 3 * uv, 'n_hot_rooms'] = 3*uv
# %%
lv = np.percentile(df['n_hot_rooms'], 1)
# %%
lv
# %%
df[(df['rainfall']<lv)]
# %%
df.rainfall[(df.rainfall <0.3*lv)] = int(0.3*lv)
# %%
#  Transposing Variables
sns.jointplot(x="crime_rate", y="price", data=df)
# %%
df.info()
# %%
df.n_hos_beds = df.n_hos_beds.fillna(df.n_hos_beds.mean())
# %%
df.crime_rate = np.log(1+df.crime_rate)
# %%
sns.jointplot(x="crime_rate", y="price",data=df)
# %%
df['avg_dist'] = (df.dist1+df.dist2+df.dist3+df.dist4)/4
# %%
del df['dist1']
del df['dist2']
del df['dist3']
del df['dist4']
# %%
del df['bus_ter']
# %%
df = pd.get_dummies(df, dtype=bool)
# %%
print(df.head(5).to_json(orient='records', indent=2))
# %%
df.head()
# %%
del df['airport_NO']
# %%
df.corr()
del df['parks']
# %%
# Building Simple Linear Regression Model

y = df["price"]
# %%
x = df[['room_num']]
# %%
from sklearn.linear_model import LinearRegression
sm = LinearRegression()
sm.fit(x,y)

# %%
sns.regplot(x="room_num", y="price", data=df)
plt.xlabel("room_num")
plt.ylabel("price")
plt.title("Simple Linear Regression: Room Number vs Price")
plt.tight_layout()
plt.show()
# %%
x_multi=df.drop("price",axis=1)

# %%
y_multi = df['price']
# %%
lm3 = LinearRegression()
lm3.fit(x_multi, y_multi)
# %%
import statsmodels.api as sm

X_sm = sm.add_constant(x_multi)  # X should be a numeric DataFrame (dummies already encoded)
ols_model = sm.OLS(y_multi, X_sm).fit()
print(ols_model.summary())
# %%
