import numpy as np
import pandas as pd
rng = np.random.default_rng(42)
hours = rng.uniform(0,10, 200)
noise = rng.normal(0, 7, 200)
score = 25 + 7 * hours + noise
score = np.clip(score, 0, 100)
df = pd.DataFrame({"hours": hours, "score": score})
df.to_csv("data.csv", index=False)
print(df.head())

