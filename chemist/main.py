# %%
import numpy as np
import pandas as pd
# %%
df = pd.read_csv(r'C:\Interview Process\DS_6CS\chemist\Alcohol_bp.csv')


# %%
import json

print(json.dumps(df.head(3).to_dict(orient='records'), indent=4, default=str))

# %%
