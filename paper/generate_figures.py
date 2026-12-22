#!/usr/bin/env python3
"""
Generate publication-quality vector PDF result figures for the ICML 2027 paper (V2 Audited).
Strictly follows ICML guidelines: no titles inside figures (captions belong in LaTeX),
clear distinction between External Baselines (2023-2026) and Ours, Type-42 embedded serif fonts.
"""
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
    "font.size": 8.2,
    "axes.labelsize": 8.6,
    "xtick.labelsize": 7.3,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 6.8,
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

r1 = json.loads((ROOT / "llm_mip" / "results_exp1_v2.json").read_text())
rm = json.loads((ROOT / "llm_mip" / "results_multimodel_zeroshot.json").read_text())
r2 = json.loads((ROOT / "llm_mip" / "results_exp2_v2.json").read_text())
r3 = json.loads((ROOT / "llm_mip" / "results_exp3_v2.json").read_text())
rt = json.loads((ROOT / "cpp_version" / "results_tabular_v2.json").read_text())
rf = json.loads((ROOT / "cpp_version" / "results_fairness_curve.json").read_text())

C_GRAY = "#7f8c8d"
C_RED = "#c0392b"
C_ORANGE = "#d35400"
C_PURPLE = "#7d3c98"
C_BLUE = "#2471a3"
C_NAVY = "#1b4f72"
C_GREEN = "#1e8449"
C_TEAL = "#117a65"


# ======================== FIG 1: EXP 1 (g=32 Ablations + Multi-Model g=128 Zero-Shot) ========================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.25, 2.55))

# Panel (a): Qwen2.5-3B g=32 (Full WT2 292 chunks) — 2.0b & 1.58b
x = np.arange(2)
w = 0.165
v_init = [r1["runs"]["2.0b_gptq_strong_none"]["ppl_wt2"], r1["runs"]["1.58b_pt2llm_full_none"]["ppl_wt2"]]
v_sota = [r1["runs"]["2.0b_gptaq_official_none"]["ppl_wt2"], r1["runs"]["1.58b_pt2llm_full_none"]["ppl_wt2"]]
v_gsc = [r1["runs"]["2.0b_gptq_strong_global_scale"]["ppl_wt2"], r1["runs"]["1.58b_pt2llm_full_global_scale"]["ppl_wt2"]]
v_jarq = [r1["runs"]["2.0b_gptq_strong_jarq_cd"]["ppl_wt2"], r1["runs"]["1.58b_pt2llm_full_jarq_cd"]["ppl_wt2"]]
v_ours = [r1["runs"]["2.0b_gptq_strong_jarq_plus_miqp"]["ppl_wt2"], r1["runs"]["1.58b_pt2llm_full_jarq_plus_miqp"]["ppl_wt2"]]

b1 = ax1.bar(x - 1.5 * w, v_init, width=w, label="Strong GPTQ / Full PT²-LLM", color=C_RED, edgecolor="black", lw=0.5)
b2 = ax1.bar(x - 0.5 * w, v_gsc, width=w, label="Ours (GlobalScaleQP, +15s)", color=C_BLUE, edgecolor="black", lw=0.5)
b3 = ax1.bar(x + 0.5 * w, v_jarq, width=w, label="JARQ-CD (2026 baseline)", color=C_ORANGE, edgecolor="black", lw=0.5)
b4 = ax1.bar(x + 1.5 * w, v_ours, width=w, label="Ours (JARQ + Joint-MIQP)", color=C_GREEN, edgecolor="black", lw=0.5)

# Also mark Official GPTAQ (2.0b) as a crisp horizontal diamond marker over the 2.0b group
ax1.axhline(r1["dense_wt2"], color=C_GRAY, linestyle=":", lw=0.95, zorder=1)
ax1.text(0.46, r1["dense_wt2"] + 0.45, f"Dense BF16 ({r1['dense_wt2']:.2f})", fontsize=6.4, color=C_GRAY, ha="center")

for bars in (b1, b2, b3, b4):
    for b in bars:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 0.35, f"{h:.2f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold")

ax1.annotate(
    "Beats JARQ-CD\n($p_{\\mathrm{MBB}}{=}2\\mathrm{e-}4$)",
    xy=(0 + 1.5 * w, v_ours[0] + 1.9), xytext=(0.45, 21.8),
    arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=0.9),
    fontsize=6.0, fontweight="bold", color=C_GREEN, ha="center",
    bbox=dict(boxstyle="round,pad=0.18", fc="#eafaf1", ec=C_GREEN, lw=0.55)
)
ax1.annotate(
    "Beats JARQ-CD\n($p_{\\mathrm{MBB}}{=}0.016$)",
    xy=(1 + 1.5 * w, v_ours[1] + 1.9), xytext=(1.05, 34.0),
    arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=0.9),
    fontsize=6.0, fontweight="bold", color=C_GREEN, ha="center",
    bbox=dict(boxstyle="round,pad=0.18", fc="#eafaf1", ec=C_GREEN, lw=0.55)
)

ax1.set_xticks(x)
ax1.set_xticklabels(["2.0-bit (3.00 eff. b)\n[GPTAQ'25 = 15.24]", "1.58-bit (2.59 eff. b)\n[Full PT²-LLM'26]"])
ax1.set_ylabel("Full WikiText-2 PPL (↓)")
ax1.set_ylim(0, 41.0)
ax1.set_xlabel("(a) Qwen2.5-3B (g=32): Ablation vs. 2023–2026 SOTA")
ax1.legend(frameon=True, loc="upper left", fontsize=5.9, framealpha=0.95)

# Panel (b): Multi-Model Zero-Shot Accuracy (5 tasks avg %) at realistic g=128 (2.25 eff. bits)
models_ord = ["qwen25_3b_g128", "llama32_3b_g128", "qwen25_7b_g128"]
m_labels = ["Qwen2.5-3B\n(3.09B)", "Llama-3.2-3B\n(3.21B)", "Qwen2.5-7B\n(7.62B)"]
xm = np.arange(len(models_ord))
wm = 0.165

zs_gptq = [rm["models"][m]["runs"]["2.0b_gptq_strong_none"]["zeroshot"]["avg_zeroshot"] for m in models_ord]
zs_gptaq = [rm["models"][m]["runs"]["2.0b_gptaq_official_none"]["zeroshot"]["avg_zeroshot"] for m in models_ord]
zs_gsc = [rm["models"][m]["runs"]["2.0b_gptq_strong_global_scale"]["zeroshot"]["avg_zeroshot"] for m in models_ord]
zs_jarq = [rm["models"][m]["runs"]["2.0b_gptq_strong_jarq_cd"]["zeroshot"]["avg_zeroshot"] for m in models_ord]
zs_miqp = [rm["models"][m]["runs"]["2.0b_gptq_strong_jarq_plus_miqp"]["zeroshot"]["avg_zeroshot"] for m in models_ord]

c1 = ax2.bar(xm - 2.0 * wm, zs_gptq, width=wm, label="Strong GPTQ'23", color=C_RED, edgecolor="black", lw=0.45)
c2 = ax2.bar(xm - 1.0 * wm, zs_gptaq, width=wm, label="Official GPTAQ'25", color=C_PURPLE, edgecolor="black", lw=0.45)
c3 = ax2.bar(xm + 0.0 * wm, zs_gsc, width=wm, label="Ours (GlobalScaleQP)", color=C_BLUE, edgecolor="black", lw=0.45)
c4 = ax2.bar(xm + 1.0 * wm, zs_jarq, width=wm, label="JARQ-CD (2026)", color=C_ORANGE, edgecolor="black", lw=0.45)
c5 = ax2.bar(xm + 2.0 * wm, zs_miqp, width=wm, label="Ours (JARQ+Joint-MIQP)", color=C_GREEN, edgecolor="black", lw=0.45)

# Dense BF16 ceiling bars per model
for idx_m, m in enumerate(models_ord):
    d_zs = rm["models"][m]["dense_bf16"]["zeroshot"]["avg_zeroshot"]
    ax2.hlines(d_zs, idx_m - 2.4 * wm, idx_m + 2.4 * wm, colors=C_GRAY, linestyles="--", lw=1.05)
    ax2.text(idx_m, d_zs + 0.9, f"Dense {d_zs:.1f}%", fontsize=6.1, color=C_GRAY, ha="center", fontweight="bold")

for bars in (c1, c3, c5):
    for b in bars:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 0.6, f"{h:.1f}", ha="center", va="bottom", fontsize=5.9, fontweight="bold")

ax2.set_xticks(xm)
ax2.set_xticklabels(m_labels)
ax2.set_ylabel("5-Task Zero-Shot Avg Acc. % (↑)")
ax2.set_ylim(28, 91)
ax2.set_xlabel("(b) Multi-Model 2.0-bit (g=128, 2.25 eff. b)")
ax2.legend(frameon=True, loc="upper left", fontsize=5.8, ncol=2, framealpha=0.95, columnspacing=0.7)

plt.tight_layout(w_pad=1.6)
fig.savefig(FIG_DIR / "fig1_llm_quant.pdf", bbox_inches="tight")
plt.close(fig)
print("Generated fig1_llm_quant.pdf")


# ======================== FIG 2: EXP 2 (Sparsity vs Official ALPS) & EXP 3 (Structured V2) ========================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.25, 2.50))

# Panel (a): EXP 2 Sparsity (Full WT2 292 chunks)
x2 = np.arange(2)
w2 = 0.19
v_sg = [r2["2:4"]["sparsegpt_official"]["ppl_wt2"], r2["unstructured70"]["sparsegpt_official"]["ppl_wt2"]]
v_pcg = [r2["2:4"]["sparsegpt_pcg"]["ppl_wt2"], r2["unstructured70"]["sparsegpt_pcg"]["ppl_wt2"]]
v_ours2 = [r2["2:4"]["exact24_pcg"]["ppl_wt2"], r2["unstructured70"]["schur_swap_pcg"]["ppl_wt2"]]
v_alps = [r2["2:4"]["alps_official"]["ppl_wt2"], r2["unstructured70"]["alps_official"]["ppl_wt2"]]

s1 = ax1.bar(x2 - 1.5 * w2, v_sg, width=w2, label="SparseGPT (official, ICML'23)", color=C_RED, edgecolor="black", lw=0.5)
s2 = ax1.bar(x2 - 0.5 * w2, v_pcg, width=w2, label="Ours (SparseGPT + PCG, 74s)", color=C_BLUE, edgecolor="black", lw=0.5)
s3 = ax1.bar(x2 + 0.5 * w2, v_ours2, width=w2, label="Ours (Exact24 / SchurSwap+PCG)", color=C_GREEN, edgecolor="black", lw=0.5)
s4 = ax1.bar(x2 + 1.5 * w2, v_alps, width=w2, label="ALPS (official, NeurIPS'24)", color=C_PURPLE, edgecolor="black", lw=0.5)

for bars in (s1, s2, s3, s4):
    for b in bars:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 0.45, f"{h:.2f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold")

ax1.set_xticks(x2)
ax1.set_xticklabels(["2:4 Semi-Structured\n(50.0% sparse)", "Unstructured 70.0%\n(exact global thresh.)"])
ax1.set_ylabel("Full WikiText-2 PPL (↓)")
ax1.set_ylim(0, 41.5)
ax1.set_xlabel("(a) EXP 2: Sparsity vs. Official ALPS (Qwen2.5-3B)")
ax1.legend(frameon=True, loc="upper left", fontsize=5.8, framealpha=0.95)

# Panel (b): EXP 3A & 3B Structured Pruning (clean non-overlapping labels + section headers)
cats = [
    "Wanda\n+Refit",
    "Fixed\nOBS",
    "Ours\nSchur",
    "Wanda\n+Refit",
    "Ours\nSchur",
    "Short\nGPT'25",
    "Ours\nMIQP",
]
wt2_s = [
    r3["exp3a"]["wanda_sp_refit"]["ppl_wt2"],
    r3["exp3a"]["fixed_group_obs"]["ppl_wt2"],
    r3["exp3a"]["post_refit_schur"]["ppl_wt2"],
    r3["exp3a"]["wanda_sp_clustered_refit"]["ppl_wt2"],
    r3["exp3a"]["post_refit_schur_clustered"]["ppl_wt2"],
    r3["exp3b"]["methods"]["shortgpt"]["ppl_wt2"],
    r3["exp3b"]["methods"]["layer_miqp_val"]["ppl_wt2"],
]
cols_s = [C_ORANGE, C_PURPLE, C_BLUE, C_ORANGE, C_GREEN, C_RED, C_GREEN]
xs = np.arange(len(cats))
bs = ax2.bar(xs, wt2_s, color=cols_s, width=0.58, edgecolor="black", lw=0.5)
ax2.axvline(2.5, color=C_GRAY, linestyle=":", lw=0.9)
ax2.axvline(4.5, color=C_GRAY, linestyle=":", lw=0.9)
for b, v in zip(bs, wt2_s):
    ax2.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.2f}", ha="center", va="bottom", fontsize=6.3, fontweight="bold")

ax2.text(1.0, 25.0, "3A: Contig. 35%", fontsize=6.3, fontweight="bold", color=C_GRAY, ha="center")
ax2.text(3.5, 25.0, "3A: Per-Ch.", fontsize=6.3, fontweight="bold", color=C_GREEN, ha="center")
ax2.text(5.5, 25.0, "3B: 7/36 Lyr", fontsize=6.3, fontweight="bold", color=C_NAVY, ha="center")

ax2.text(3.5, 20.6, "−6.4 PPL\n(per-ch.+refit)", fontsize=5.9, fontweight="bold", color=C_GREEN, ha="center",
         bbox=dict(boxstyle="round,pad=0.14", fc="#eafaf1", ec=C_GREEN, lw=0.5))
ax2.text(5.5, 19.3, "Gap 0.00%\n$p_{\\mathrm{MBB}}{=}2\\mathrm{e-}4$", fontsize=5.9, fontweight="bold", color=C_GREEN, ha="center",
         bbox=dict(boxstyle="round,pad=0.14", fc="#eafaf1", ec=C_GREEN, lw=0.5))

ax2.set_xticks(xs)
ax2.set_xticklabels(cats, fontsize=6.4)
ax2.set_ylabel("Full WikiText-2 PPL (↓)")
ax2.set_ylim(0, 27.5)
ax2.set_xlabel("(b) EXP 3: Structured MLP (35%) & Layer Drop")

plt.tight_layout(w_pad=1.6)
fig.savefig(FIG_DIR / "fig2_llm_sparsity_struct.pdf", bbox_inches="tight")
plt.close(fig)
print("Generated fig2_llm_sparsity_struct.pdf")


# ======================== FIG 3: EXP 0 Tabular Ablation #6 & Fairness Pareto Curve ========================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.45))

# Panel (a): Student 78.7% Sparsity (10 seeds, Ablation #6!)
st = rt["student_extreme_82"]
keys_t = ["torch_dense", "torch_mp", "torch_mp_ft", "torch_mp_ft_lp", "torch_mp_layer_ft_lp", "annip"]
lbls_t = ["Dense\nAdamW", "MagP\n(no FT)", "MagP\n+FT", "MagP\n+FT+LP", "LayerMP\n+FT+LP", "Ours\nMode 4"]
means_t = [float(np.mean([r["test_mae"] for r in st[k]])) for k in keys_t]
stds_t = [float(np.std([r["test_mae"] for r in st[k]])) for k in keys_t]
cols_t = [C_GRAY, C_ORANGE, C_RED, C_PURPLE, C_BLUE, C_GREEN]

bt = ax1.bar(lbls_t, means_t, yerr=stds_t, capsize=2.5, color=cols_t, width=0.56, edgecolor="black", lw=0.5)
ax1.set_yscale("log")
ax1.set_ylim(1.1, 38)
ax1.set_ylabel("Test MAE, 10 seeds (log, ↓)")
ax1.set_xlabel("(a) Student (78.7% sparse): Ablation #6")
for b, v in zip(bt, means_t):
    ax1.text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v:.2f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
ax1.annotate(
    "Beats LayerMP+FT+LP\n(9/10, $p{=}0.0039$)",
    xy=(5.0, means_t[5] * 1.55), xytext=(3.8, 12.5),
    arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=0.95),
    fontsize=6.3, fontweight="bold", color=C_GREEN, ha="center",
    bbox=dict(boxstyle="round,pad=0.18", fc="#eafaf1", ec=C_GREEN, lw=0.55)
)

# Panel (b): Full Fairness Pareto Frontier on EXACT SAME Frozen Features (5 seeds)
lp_d = rf["hard_mean_logit_lp"]
sf_d = rf["soft_prob_penalty_frozen"]
lp_eps = ["None", "0.5", "0.25", "0.1", "0.05", "0.02", "0.005"]
sf_lam = ["0.0", "0.5", "2.0", "5.0", "15.0", "50.0", "150.0"]

lp_x = [lp_d[e]["prob_disp"] for e in lp_eps]
lp_y = [lp_d[e]["f1"] for e in lp_eps]
sf_x = [sf_d[l]["prob_disp"] for l in sf_lam]
sf_y = [sf_d[l]["f1"] for l in sf_lam]

ax2.plot(sf_x, sf_y, "-s", color=C_RED, lw=1.35, markersize=4.8, markeredgecolor="black", markeredgewidth=0.45,
         label="Soft Prob-Parity Penalty ($\\lambda$ sweep)")
ax2.plot(lp_x, lp_y, "-*", color=C_GREEN, lw=1.5, markersize=7.5, markeredgecolor="black", markeredgewidth=0.45,
         label="Ours Hard Mean-Logit LP (35-knot, $\\varepsilon$)")

ax2.annotate("$\\varepsilon{=}0.005$\n(cert. $\\leq 0.005$)", xy=(lp_x[-1], lp_y[-1]), xytext=(1.9, 57.32),
             arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=0.9),
             fontsize=6.2, fontweight="bold", color=C_GREEN,
             bbox=dict(boxstyle="round,pad=0.15", fc="#eafaf1", ec=C_GREEN, lw=0.45))
ax2.annotate("Unconstrained", xy=(lp_x[0], lp_y[0]), xytext=(6.0, 57.55),
             arrowprops=dict(arrowstyle="->", color=C_GRAY, lw=0.75),
             fontsize=6.2, color=C_GRAY)

ax2.set_xlabel("(b) Churn Test Prob. Disparity % (↓, frozen feats.)")
ax2.set_ylabel("Test F1 Score %, 5 seeds (↑)")
ax2.set_xlim(0.7, 10.0)
ax2.set_ylim(55.6, 58.4)
ax2.legend(frameon=True, loc="lower right", fontsize=6.1, framealpha=0.94)

plt.tight_layout(w_pad=1.8)
fig.savefig(FIG_DIR / "fig3_tabular_ablations.pdf", bbox_inches="tight")
plt.close(fig)
print("Generated fig3_tabular_ablations.pdf")
