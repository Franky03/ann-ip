#!/usr/bin/env python3
"""Generate publication-quality vector PDF result figures for the ICML 2027 paper (no titles inside figures)."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.4,
    "axes.labelsize": 8.8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.24,
    "grid.linestyle": "--",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

ROOT = Path("/home/kaiky/ann-ip")
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

with open(ROOT / "llm_mip" / "results_exp1_quant.json") as f:
    r1 = json.load(f)
with open(ROOT / "llm_mip" / "results_exp2_sparse.json") as f:
    r2 = json.load(f)
with open(ROOT / "llm_mip" / "results_exp3_structured.json") as f:
    r3 = json.load(f)
with open(ROOT / "llm_mip" / "results_sota_2025.json") as f:
    rs = json.load(f)

C_GRAY = "#7f8c8d"
C_RED = "#c0392b"
C_ORANGE = "#d35400"
C_BLUE = "#2471a3"
C_DARK = "#1b4f72"
C_GREEN = "#1e8449"
C_TEAL = "#117a65"

# ======================== FIG 1: LLM 2.0-bit & 1.58-bit PTQ (incl. 2025/2026 SOTA) ========================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.38))

labels_2b = ["Dense\nBF16", "GPTQ\n(ICLR'23)", "GPTAQ\n(ICML'25)", "GPTQ+\nMIQP", "GPTAQ+\nMIQP"]
vals_2b = [
    r1["dense_bf16"],
    r1["2.0bit"]["gptq"]["ppl"],
    rs["exp1_2025"]["2.0bit"]["gptaq"]["ppl"],
    r1["2.0bit"]["annip_miqp"]["ppl"],
    rs["exp1_2025"]["2.0bit"]["gptaq_miqp"]["ppl"],
]
cols_2b = [C_GRAY, C_RED, C_ORANGE, C_BLUE, C_GREEN]
bars1 = ax1.bar(labels_2b, vals_2b, color=cols_2b, width=0.56, edgecolor="black", linewidth=0.55)
ax1.set_ylabel("WikiText-2 PPL (↓)")
ax1.set_ylim(0, 70)
ax1.set_xlabel("(a) 2.0-bit PTQ (group size 32, 0 extra bits)")
for b, v in zip(bars1, vals_2b):
    ax1.text(b.get_x() + b.get_width() / 2, v + 1.3, f"{v:.2f}", ha="center", va="bottom", fontweight="bold", fontsize=7.3)
ax1.annotate(
    "Beats GPTAQ'25\n(113/128, p=8.7e-20)",
    xy=(4.0, vals_2b[4] + 6.5), xytext=(3.15, 52.0),
    arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.05),
    fontsize=6.8, color=C_GREEN, fontweight="bold", ha="center",
    bbox=dict(boxstyle="round,pad=0.22", fc="#eafaf1", ec=C_GREEN, lw=0.65),
)

labels_158 = ["GPTQ\n(ICLR'23)", "GPTAQ\n(ICML'25)", "GPTAQ+\nMIQP", "PT²-LLM\n(ICLR'26)", "PT²-LLM\n+MIQP"]
vals_158 = [
    r1["1.58bit"]["gptq"]["ppl"],
    rs["exp1_2025"]["1.58bit"]["gptaq"]["ppl"],
    rs["exp1_2025"]["1.58bit"]["gptaq_miqp"]["ppl"],
    rs["exp1_2025"]["1.58bit"]["pt2llm"]["ppl"],
    rs["exp1_2025"]["1.58bit"]["pt2llm_miqp"]["ppl"],
]
cols_158 = [C_RED, C_ORANGE, C_BLUE, "#8e44ad", C_GREEN]
bars2 = ax2.bar(labels_158, vals_158, color=cols_158, width=0.56, edgecolor="black", linewidth=0.55)
ax2.set_yscale("log")
ax2.set_ylabel("WikiText-2 PPL (log, ↓)")
ax2.set_ylim(18, 3600)
ax2.set_xlabel("(b) 1.58-bit Ternary PTQ ({-1, 0, +1})")
for b, v in zip(bars2, vals_158):
    lbl = f"{v:.0f}" if v >= 100 else f"{v:.1f}"
    ax2.text(b.get_x() + b.get_width() / 2, v * 1.13, lbl, ha="center", va="bottom", fontweight="bold", fontsize=7.3)
ax2.annotate(
    "-31% vs PT²-LLM'26\n(120/128, p=2.6e-15)",
    xy=(4.0, vals_158[4] * 1.55), xytext=(3.05, 860),
    arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.05),
    fontsize=6.8, color=C_GREEN, fontweight="bold", ha="center",
    bbox=dict(boxstyle="round,pad=0.22", fc="#eafaf1", ec=C_GREEN, lw=0.65),
)

plt.tight_layout(w_pad=1.9)
fig.savefig(FIG_DIR / "fig1_llm_quant.pdf", bbox_inches="tight")
plt.close(fig)

# ======================== FIG 2: LLM Sparsity (incl. ALPS) & Structured Pareto (incl. SlimGPT) ========================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.45))

x = np.arange(2)
w = 0.19
v_wanda = [r2["2:4"]["wanda"]["ppl"], r2["unstructured70"]["wanda"]["ppl"]]
v_sgpt = [r2["2:4"]["sparsegpt"]["ppl"], r2["unstructured70"]["sparsegpt"]["ppl"]]
v_alps = [rs["exp2_2024"]["2:4"]["alps"]["ppl"], rs["exp2_2024"]["unstructured70"]["alps"]["ppl"]]
v_ours = [r2["2:4"]["annip_refit_only"]["ppl"], r2["unstructured70"]["annip_refit_only"]["ppl"]]

b1 = ax1.bar(x - 1.5*w, v_wanda, width=w, label="Wanda (ICLR'24)", color=C_ORANGE, edgecolor="black", linewidth=0.5)
b2 = ax1.bar(x - 0.5*w, v_sgpt, width=w, label="SparseGPT (ICML'23)", color=C_RED, edgecolor="black", linewidth=0.5)
b3 = ax1.bar(x + 0.5*w, v_alps, width=w, label="ALPS (NeurIPS'24)", color=C_BLUE, edgecolor="black", linewidth=0.5)
b4 = ax1.bar(x + 1.5*w, v_ours, width=w, label="Ours PCG (2.9× faster)", color=C_GREEN, edgecolor="black", linewidth=0.5)

ax1.set_yscale("log")
ax1.set_ylim(9, 290)
ax1.set_xticks(x)
ax1.set_xticklabels(["2:4 Tensor-Core\n(50% sparse)", "Unstructured\n(70% sparse)"])
ax1.set_ylabel("WikiText-2 PPL (log, ↓)")
ax1.set_xlabel("(a) Sparse Compression vs. 2023–2024 SOTA")
ax1.legend(frameon=True, loc="upper left", fontsize=6.4, ncol=1, framealpha=0.92)
for bars in (b1, b2, b3, b4):
    for b in bars:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h * 1.08, f"{h:.1f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold")

pts = [
    ("Dense BF16\n(3.09B)", r3["dense"]["lat_ms"], r3["dense"]["ppl"], C_GRAY, "o", (-24, 11)),
    ("ShortGPT'25\n(7/36 lyrs)", r3["exp3b_layers"]["shortgpt"]["lat_ms"], r3["exp3b_layers"]["shortgpt"]["ppl"], C_RED, "s", (7, -3)),
    ("Ours Layer-MIQP\n(Gap 0.00%)", r3["exp3b_layers"]["annip_layer_miqp"]["lat_ms"], r3["exp3b_layers"]["annip_layer_miqp"]["ppl"], C_GREEN, "*", (-52, -23)),
    ("Mag-SP (35%)", r3["exp3a_mlp"]["magnitude_sp"]["lat_ms"], r3["exp3a_mlp"]["magnitude_sp"]["ppl"], C_ORANGE, "^", (6, -3)),
    ("Wanda-SP (35%)", r3["exp3a_mlp"]["wanda_sp"]["lat_ms"], r3["exp3a_mlp"]["wanda_sp"]["ppl"], C_BLUE, "D", (6, -4)),
    ("SlimGPT'24\n(35% MLP)", rs["exp3a_2024"]["slimgpt"]["lat_ms"], rs["exp3a_2024"]["slimgpt"]["ppl"], "#8e44ad", "P", (7, -6)),
    ("Ours Gram-MIQP\n+Refit (35% MLP)", rs["exp3a_2024"]["annip_gram_obs"]["lat_ms"], rs["exp3a_2024"]["annip_gram_obs"]["ppl"], C_DARK, "*", (-20, 12)),
]
for lbl, lx, ly, col, mk, offset in pts:
    sz = 110 if mk == "*" else 46
    ax2.scatter([lx], [ly], c=col, marker=mk, s=sz, edgecolors="black", linewidths=0.55, zorder=4)
    ax2.annotate(lbl, (lx, ly), xytext=offset, textcoords="offset points", fontsize=6.5,
                 fontweight="bold" if "Ours" in lbl else "normal", color=col if "Ours" in lbl else "#222222")

ax2.set_xlabel("(b) Measured RTX 5090 Latency, ms (↓)")
ax2.set_ylabel("WikiText-2 PPL (↓)")
ax2.set_xlim(25.5, 47.5)
ax2.set_ylim(5, 41)

plt.tight_layout(w_pad=1.9)
fig.savefig(FIG_DIR / "fig2_llm_sparsity_struct.pdf", bbox_inches="tight")
plt.close(fig)

# ======================== FIG 3: Tabular 10-Seed Extreme Sparsity & Fairness ========================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.35))

m_lbls = ["Dense\nAdamW", "MagP\n(no FT)", "MagP\n+80ep FT", "Ours MIP\n(no FT)", "Ours\n(Full)"]
m_means = [1.6699, 16.0142, 9.0288, 1.7598, 1.6647]
m_stds = [0.0307, 0.4427, 7.5626, 0.0326, 0.0266]
m_cols = [C_GRAY, C_ORANGE, C_RED, C_BLUE, C_GREEN]
bars = ax1.bar(m_lbls, m_means, yerr=m_stds, capsize=3, color=m_cols, width=0.54, edgecolor="black", linewidth=0.55)
ax1.set_ylabel("Test MAE, 10 seeds (↓)")
ax1.set_ylim(0, 20.5)
ax1.set_xlabel("(a) Student (10k) at 81.8% Sparsity")
for b, v, s in zip(bars, m_means, m_stds):
    ax1.text(b.get_x() + b.get_width() / 2, v + s + 0.45, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")

f_pts = [
    ("PyTorch\nUnconstrained", 7.062, 57.928, 1.192, C_GRAY, "o", (-34, 10)),
    ("PyTorch +\nSoft Penalty", 1.220, 54.210, 0.845, C_RED, "s", (10, -8)),
    ("Ours Hard-Fair\nConvex BCE LP", 2.787, 57.185, 1.296, C_GREEN, "*", (-24, -29)),
]
for lbl, fx, fy, fstd, col, mk, off in f_pts:
    ax2.errorbar([fx], [fy], xerr=[fstd], fmt=mk, color=col, markersize=8.5 if mk == "*" else 6,
                 markeredgecolor="black", markeredgewidth=0.55, capsize=3, elinewidth=1.0, zorder=4)
    ax2.annotate(lbl, (fx, fy), xytext=off, textcoords="offset points", fontsize=7.1,
                 fontweight="bold" if "Ours" in lbl else "normal", color=col if "Ours" in lbl else "#222222")

ax2.set_xlabel("(b) Gender Disparity %, lower=fairer (↓)")
ax2.set_ylabel("Test F1 Score % (↑)")
ax2.set_xlim(0.0, 9.2)
ax2.set_ylim(53.0, 59.8)

plt.tight_layout(w_pad=2.0)
fig.savefig(FIG_DIR / "fig3_tabular_ablations.pdf", bbox_inches="tight")
plt.close(fig)
print("Regenerated 2024-2026 SOTA result PDF figures.")
