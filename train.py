import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression  
df = pd.read_csv("data.csv")
x = df[["hours"]]
y = df["score"]
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size = 0.2, random_state = 42)
model = LinearRegression()
model.fit(x_train, y_train)
print("slope:", model.coef_[0])
print("intercept:", model.intercept_)
from sklearn.metrics import mean_absolute_error, r2_score
pred = model.predict(x_test)
print("average error:",  mean_absolute_error(y_test, pred))
print("r2:", r2_score(y_test, pred))

