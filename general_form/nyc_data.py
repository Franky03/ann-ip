import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv("nyc-east-river-bicycle-counts.csv")

df["Date"] = pd.to_datetime(df["Date"]) 
print(len(df))

df = df.drop(["Unnamed: 0", "Day"], axis=1)

#df["Total"] = df["Brooklyn Bridge"] + df["Manhattan Bridge"] + df["Williamsburg Bridge"] + df["Queensboro Bridge"]


df.rename(columns={
          "High Temp (°F)": "high_temp",
          "Low Temp (°F)": "low_temp",
          "Precipitation": "precipitation",
          "Total": "total",
}, inplace=True)

print(df.head())

df = df.drop(["Brooklyn Bridge", "Manhattan Bridge", "Williamsburg Bridge", "Queensboro Bridge"], axis=1)

df["total"] = df["total"].rolling(window=7).mean()

# apply log2 to total
df["total"] = df["total"].apply(lambda x: np.log2(x + 1))

for i in range(1, 4):
    df[f"total_t{i}"] = df["total"].shift(i)

df["day_of_week"] = pd.to_datetime(df["Date"]).dt.dayofweek

df["day_sine"] = df["day_of_week"].apply(lambda x: np.sin(2 * np.pi * x / 6))
df["day_cosine"] = df["day_of_week"].apply(lambda x: np.cos(2 * np.pi * x / 6))

df = df.dropna()

df.to_csv("data.csv", index=False)

plt.figure(figsize=(10, 6))
plt.plot(df.index, df["total"], label="Total", color='blue', linewidth=2)
plt.title("Total de bicicletas ao longo do tempo")
plt.xlabel("Data")
plt.ylabel("Total")
plt.xticks(rotation=45)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("total.png")
