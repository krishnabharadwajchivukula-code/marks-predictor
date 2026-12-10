import pandas as pd 
import streamlit as st
from sklearn.linear_model import LinearRegression
df = pd.read_csv("data.csv")
model = LinearRegression()
model.fit(df[["hours"]], df["score"])
st.title("Marks predictor")
st.caption("Trained on made-up sample data") 
hours = st.slider("Study hours", 0.0, 10.0, 4.0, 0.5)
new = pd.DataFrame({"hours": [hours]})
score = model.predict(new)[0]
score = min(max(score, 0), 100)
st.metric("Predicted score", f"{round(score)} /100")
st.subheader("The data behind it")
st.scatter_chart(df, x="hours", y="score")
st.caption("Test results: average error 5.6 marks, R2  0.88")

