import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv(r'C:\Interview Process\DS_6CS\LinearReg\House_Price.csv')


# %%
print(df.head(5).to_json(orient='records', indent=2))
# %%