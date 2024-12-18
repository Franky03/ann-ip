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
df["high_temp"] = df["high_temp"].apply(lambda x: np.log2(x + 1))
df["low_temp"] = df["low_temp"].apply(lambda x: np.log2(x + 1))

for i in range(1, 4):
    df[f"total_t{i}"] = df["total"].shift(i)

df = df.dropna()

#df.reset_index(drop=True, inplace=True)
#df.sort_values("Date", inplace=True)
#df.set_index("Date", inplace=True)

df.to_csv("data.csv", index=False)

plt.figure(figsize=(10, 6))

# Plotando o total
plt.plot(df.index, df["total"], label="Total de bicicletas", color='blue', linewidth=2)

# Plotando high_temp e low_temp com um segundo eixo
ax2 = plt.gca().twinx()
ax2.plot(df.index, df["high_temp"], label="Temperatura Máxima", color='red', linestyle='--', linewidth=1.5)
ax2.plot(df.index, df["low_temp"], label="Temperatura Mínima", color='green', linestyle='--', linewidth=1.5)

# Adicionando títulos e rótulos
plt.title("Total de bicicletas e temperaturas ao longo do tempo")
plt.xlabel("Data")
plt.ylabel("Total de bicicletas", color='blue')
ax2.set_ylabel("Temperatura (°C)", color='red')

# Ajustando ticks e grid
plt.xticks(rotation=45)
plt.grid(True, linestyle='--', alpha=0.5)

# Adicionando as legendas para ambos os eixos
fig_legend = plt.gcf().legend(loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=3)

# Ajuste do layout e salvamento
plt.tight_layout()
plt.savefig("total_with_temp.png", bbox_extra_artists=(fig_legend,), bbox_inches='tight')


plt.clf()

# plotar a matriz de correlação das variáveis 
plt.figure(figsize=(10, 6))
corr = df.corr()
plt.matshow(corr, cmap='coolwarm', fignum=1)
plt.xticks(range(len(corr.columns)), corr.columns, rotation=45)
plt.yticks(range(len(corr.columns)), corr.columns)
plt.colorbar()
plt.savefig("correlation.png")
