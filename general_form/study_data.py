import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

file_path = "mock_kaggle.csv"
data = pd.read_csv(file_path)
# filtrar somente de 2015 pra frente
# transformar a coluna data em datetime

data = data[data["data"] >= "2015-01-01"]
data = data.reset_index(drop=True)

data["venda"] = data["venda"].rolling(window=7).mean()

# apply log2
data["venda"] = data["venda"].apply(lambda x: np.log2(x + 1))

# Criar lags
data["venda_t1"] = data["venda"].shift(1)
data["venda_t2"] = data["venda"].shift(2)
data["venda_t3"] = data["venda"].shift(3)

data["dia_semana"] = pd.to_datetime(data["data"]).dt.dayofweek
data["mes"] = pd.to_datetime(data["data"]).dt.month
data["quarter"] = pd.to_datetime(data["data"]).dt.quarter

# transformar dia_semana em seno e cosseno
data["dia_seno"] = data["dia_semana"].apply(lambda x: np.sin(2 * np.pi * x / 6))
data["dia_cos"] = data["dia_semana"].apply(lambda x: np.cos(2 * np.pi * x / 6))  

# transformar mes em seno e cosseno
data["mes_seno"] = data["mes"].apply(lambda x: np.sin(2 * np.pi * x / 12))
data["mes_cos"] = data["mes"].apply(lambda x: np.cos(2 * np.pi * x / 12))

# transformar quarter em seno e cosseno
data["quarter_seno"] = data["quarter"].apply(lambda x: np.sin(2 * np.pi * x / 4))
data["quarter_cos"] = data["quarter"].apply(lambda x: np.cos(2 * np.pi * x / 4))

# Remover linhas com valores NaN gerados pelos lags
data = data.dropna()

# Salvar em um novo arquivo CSV
data.to_csv("data.csv", index=False)

print("Arquivo transformado salvo como 'data.csv'.")

data.sort_values("data", inplace=True)

plt.figure(figsize=(10, 6))
plt.plot(data.index, data["venda"], label="Vendas", color='blue', linewidth=2)
plt.title("Vendas ao Longo do Tempo")
plt.xlabel("Data")
plt.ylabel("Vendas")
plt.xticks(rotation=45)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("vendas.png")

plt.clf()

# plotar a matriz de correlação das variáveis 
plt.figure(figsize=(10, 6))
corr = data.corr()
plt.matshow(corr, cmap='coolwarm', fignum=1)
plt.xticks(range(len(corr.columns)), corr.columns, rotation=45)
plt.yticks(range(len(corr.columns)), corr.columns)
plt.colorbar()
plt.savefig("correlation.png")
