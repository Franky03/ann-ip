import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Função para calcular as métricas
def compute_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return mae, mse, r2

# Leitura dos CSVs
# Ajuste os nomes dos arquivos se necessário
df_torch = pd.read_csv("results_torch.csv")
df_gurobi = pd.read_csv("results_gurobi.csv")

# Exemplo de estrutura assumida: uma coluna 'y_test' e uma ou mais colunas 'y_pred'
# Se houver mais de uma coluna de predição, a média entre elas será usada (ou ajuste conforme seu caso)
if "y_pred" in df_torch.columns:
    y_pred_torch = df_torch["y_pred"]
elif any("y_pred" in col for col in df_torch.columns):
    y_pred_cols = [col for col in df_torch.columns if "y_pred" in col]
    y_pred_torch = df_torch[y_pred_cols].mean(axis=1)
else:
    raise ValueError("Coluna de predição não encontrada em results_torch.csv")

if "y_pred" in df_gurobi.columns:
    y_pred_gurobi = df_gurobi["y_pred"]
elif any("y_pred" in col for col in df_gurobi.columns):
    y_pred_cols = [col for col in df_gurobi.columns if "y_pred" in col]
    y_pred_gurobi = df_gurobi[y_pred_cols].mean(axis=1)
else:
    raise ValueError("Coluna de predição não encontrada em results_gurobi.csv")

y_test_torch = df_torch["y_test"]
y_test_gurobi = df_gurobi["y_test"]

# Cálculo das métricas
mae_torch, mse_torch, r2_torch = compute_metrics(y_test_torch, y_pred_torch)
mae_gurobi, mse_gurobi, r2_gurobi = compute_metrics(y_test_gurobi, y_pred_gurobi)

print("Métricas Torch:")
print(f"MAE: {mae_torch:.4f}, MSE: {mse_torch:.4f}, R2: {r2_torch:.4f}")

print("\nMétricas Gurobi:")
print(f"MAE: {mae_gurobi:.4f}, MSE: {mse_gurobi:.4f}, R2: {r2_gurobi:.4f}")

# --- Gráficos ---

# 1. Gráfico de dispersão (scatter) comparando y_test vs y_pred
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.scatter(y_test_torch, y_pred_torch, alpha=0.6, color='blue')
plt.plot([y_test_torch.min(), y_test_torch.max()],
         [y_test_torch.min(), y_test_torch.max()], 'r--', label='Ideal')
plt.title("Torch: y_test vs y_pred")
plt.xlabel("y_test")
plt.ylabel("y_pred")
plt.legend()

plt.subplot(1, 2, 2)
plt.scatter(y_test_gurobi, y_pred_gurobi, alpha=0.6, color='green')
plt.plot([y_test_gurobi.min(), y_test_gurobi.max()],
         [y_test_gurobi.min(), y_test_gurobi.max()], 'r--', label='Ideal')
plt.title("Gurobi: y_test vs y_pred")
plt.xlabel("y_test")
plt.ylabel("y_pred")
plt.legend()

plt.tight_layout()
plt.savefig("scatter_plot.png")

# 2. Histogramas dos resíduos (erro: y_test - y_pred)
residuals_torch = y_test_torch - y_pred_torch
residuals_gurobi = y_test_gurobi - y_pred_gurobi

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
sns.histplot(residuals_torch, kde=True, color='blue')
plt.title("Torch: Distribuição dos Resíduos")
plt.xlabel("Resíduo (y_test - y_pred)")

plt.subplot(1, 2, 2)
sns.histplot(residuals_gurobi, kde=True, color='green')
plt.title("Gurobi: Distribuição dos Resíduos")
plt.xlabel("Resíduo (y_test - y_pred)")

plt.tight_layout()
plt.savefig("residuals_hist.png")