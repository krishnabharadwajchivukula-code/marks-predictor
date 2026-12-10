import pandas as pd
import matplotlib.pyplot as plt
df = pd.read_csv("data.csv")
plt.scatter(df["hours"], df["score"])
plt.xlabel("study hours")
plt.ylabel("score")
plt.title("study hours vs score")
plt.savefig("plot.png")
plt.show()
 
