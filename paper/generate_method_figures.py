#!/usr/bin/env python3
"""
Generate publication-quality vector PDF method figures for the ICML 2027 paper.
Strictly follows ICML guidelines: no titles inside figures (captions belong in LaTeX),
serif typography, Type-42 embedded vector fonts, clean colorblind-friendly palette.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.4,
    "axes.labelsize": 8.6,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

ROOT = Path("/home/kaiky/ann-ip")
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
REAL_DATA_PATH = Path("/home/kaiky/.gemini/antigravity-cli/brain/ef8bfa7e-8543-4996-80d1-072efbbc1cf4/scratch/method_real_data.npz")

C_GRAY = "#5d6d7e"
C_RED = "#c0392b"
C_RED_BG = "#fdedec"
C_ORANGE = "#d35400"
C_BLUE = "#2471a3"
C_BLUE_BG = "#ebf5fb"
C_NAVY = "#1b4f72"
C_GREEN = "#1e8449"
C_GREEN_BG = "#eafaf1"
C_DARK = "#1c2833"


def draw_box(ax, x, y, w, h, text, fc="white", ec=C_DARK, lw=0.9, fontsize=7.4,
             body_delta=0.65, bold_first=True, text_color=C_DARK, radius=0.015,
             zorder=3, pad=0.0, top_margin=0.0, bottom_margin=0.0):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad={pad},rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder
    )
    ax.add_patch(box)
    lines = text.split("\n")
    usable_h = h - top_margin - bottom_margin
    y_top = y + h - top_margin
    if bold_first and len(lines) > 1:
        n = len(lines)
        step = usable_h / (n + 0.45)
        start_y = y_top - step * 0.72
        for idx, line in enumerate(lines):
            ax.text(
                x + w / 2.0, start_y - idx * step, line,
                ha="center", va="center",
                fontsize=fontsize if idx == 0 else fontsize - body_delta,
                fontweight="bold" if idx == 0 else "normal",
                color=ec if idx == 0 else text_color,
                zorder=zorder + 1,
            )
    else:
        ax.text(
            x + w / 2.0, y + bottom_margin + usable_h / 2.0, text,
            ha="center", va="center", fontsize=fontsize,
            fontweight="bold" if bold_first else "normal",
            color=text_color, zorder=zorder + 1,
        )


def draw_arrow(ax, x1, y1, x2, y2, color=C_DARK, lw=1.1, style="-|>", rad=0.0, zorder=4):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style, mutation_scale=9.0,
        color=color, linewidth=lw,
        connectionstyle=f"arc3,rad={rad}", zorder=zorder
    )
    ax.add_patch(arr)


# ==============================================================================
# FIGURE 1 (HERO): Unified Architecture Overview Pipeline
# ==============================================================================
def make_fig_overview():
    fig, ax = plt.subplots(figsize=(7.25, 2.75))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Background swimlanes
    lane1 = FancyBboxPatch(
        (0.262, 0.555), 0.732, 0.425,
        boxstyle="round,pad=0.0,rounding_size=0.018",
        facecolor="#f8fbfd", edgecolor="#aed6f1", linewidth=0.85, linestyle="--", zorder=1
    )
    ax.add_patch(lane1)
    ax.text(0.276, 0.944, "Regime 1: Non-Linear MLPs (10k samples, coupled activations)",
            fontsize=7.2, fontweight="bold", color=C_NAVY, ha="left", va="center", zorder=2)

    lane2 = FancyBboxPatch(
        (0.262, 0.02), 0.732, 0.50,
        boxstyle="round,pad=0.0,rounding_size=0.018",
        facecolor="#f4fbf7", edgecolor="#a9dfbf", linewidth=0.85, linestyle="--", zorder=1
    )
    ax.add_patch(lane2)
    ax.text(0.276, 0.486, r"Regime 2: 3B–7B Transformer LLMs ($99.9\%$ linear projections $Y = XW^\top$)",
            fontsize=7.2, fontweight="bold", color=C_GREEN, ha="left", va="center", zorder=2)

    # Left: Monolithic MIQCP Barrier (taller box with dedicated bottom margin for red pill)
    draw_box(
        ax, 0.006, 0.14, 0.196, 0.72,
        "Monolithic MIQCP\nCoupled weights & ReLUs\n$\\theta_{ij}^k = w_{ij} h_i^k$ (bilinear)\n21,760 QCs (11-16-16-1)\nMcCormick slack $\\frac{1}{4}\\Delta w\\Delta h$",
        fc=C_RED_BG, ec=C_RED, lw=1.15, fontsize=7.4, body_delta=0.75, bottom_margin=0.145
    )
    draw_box(
        ax, 0.022, 0.168, 0.164, 0.095,
        "Stalls at 100% Gap",
        fc=C_RED, ec=C_RED, lw=0.6, fontsize=6.9, bold_first=True, text_color="white", radius=0.012, zorder=5
    )

    # Central decomposition arrows & cleanly separated badge
    draw_arrow(ax, 0.205, 0.63, 0.274, 0.74, color=C_NAVY, lw=1.3)
    draw_arrow(ax, 0.205, 0.37, 0.274, 0.26, color=C_GREEN, lw=1.3)
    ax.text(0.232, 0.525, "Exact\nDecomp.", fontsize=6.5, fontweight="bold",
            color=C_DARK, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=C_GRAY, lw=0.65), zorder=6)

    # --- REGIME 1 (MLP) BOXES ---
    draw_box(
        ax, 0.276, 0.59, 0.186, 0.315,
        "1. Grad. Sensitivity\n1 backward pass\n$\\omega_{k,j} \\propto |\\partial\\mathcal{L}/\\partial h_{j,k}|$\nHard-example batch",
        fc="white", ec=C_BLUE, lw=0.95, fontsize=7.1, body_delta=0.65
    )
    draw_arrow(ax, 0.464, 0.748, 0.490, 0.748, color=C_BLUE, lw=1.1)

    draw_box(
        ax, 0.492, 0.59, 0.228, 0.315,
        "2. Parallel Neuron MIPs\n0 bilinearities (16 cores)\nSparse mask M (Mode 4)\nor 1.58b Ternary (Mode 5)",
        fc=C_BLUE_BG, ec=C_BLUE, lw=1.05, fontsize=7.1, body_delta=0.65
    )
    draw_arrow(ax, 0.722, 0.748, 0.748, 0.748, color=C_BLUE, lw=1.1)

    draw_box(
        ax, 0.750, 0.59, 0.232, 0.315,
        "3. Convex Output LP\n35-tangent BCE (err<0.0025)\nMean-logit parity (Eq. 2)\n78.7% sparse, 0.00% gap",
        fc=C_GREEN_BG, ec=C_GREEN, lw=1.05, fontsize=7.1, body_delta=0.65
    )

    # --- REGIME 2 (LLM) BOXES ---
    draw_box(
        ax, 0.276, 0.072, 0.195, 0.37,
        "Exact Layer Hessian\n$H = \\frac{2}{T}X^\\top X + \\lambda_d I$\n0 activation binaries\nSample-count invariant\nExact quadratic $\\mathcal{E}_j(w_j)$",
        fc="white", ec=C_GREEN, lw=1.05, fontsize=7.1, body_delta=0.72
    )

    draw_arrow(ax, 0.473, 0.365, 0.512, 0.395, color=C_GREEN, lw=1.1)
    draw_arrow(ax, 0.473, 0.256, 0.512, 0.256, color=C_NAVY, lw=1.1)
    draw_arrow(ax, 0.473, 0.148, 0.512, 0.118, color=C_GREEN, lw=1.1)

    draw_box(
        ax, 0.514, 0.338, 0.264, 0.114,
        "GlobalScaleQP + Joint Block-MIQP\nExact $u{=}\\alpha b$ coupled $(q,\\alpha,z)$ (Eq. 5)",
        fc=C_GREEN_BG, ec=C_GREEN, lw=0.95, fontsize=6.65, body_delta=0.65
    )
    draw_box(
        ax, 0.514, 0.199, 0.264, 0.114,
        "Masked PCG + Schur Swaps (GPU)\nBidirectional active-support refit (Eq. 7)",
        fc=C_BLUE_BG, ec=C_NAVY, lw=0.95, fontsize=6.65, body_delta=0.65
    )
    draw_box(
        ax, 0.514, 0.060, 0.264, 0.114,
        "Post-Refit Schur & Layer-MIQP\n35% MLP slice + 36-layer drop (Eq. 9)",
        fc=C_GREEN_BG, ec=C_GREEN, lw=0.95, fontsize=6.65, body_delta=0.65
    )

    draw_arrow(ax, 0.780, 0.395, 0.802, 0.395, color=C_GREEN, lw=1.0)
    draw_arrow(ax, 0.780, 0.256, 0.802, 0.256, color=C_NAVY, lw=1.0)
    draw_arrow(ax, 0.780, 0.117, 0.802, 0.117, color=C_GREEN, lw=1.0)

    draw_box(
        ax, 0.804, 0.341, 0.178, 0.108,
        "1.58b / 2.0b PTQ\nBeats GPTAQ, PT² & JARQ",
        fc="white", ec=C_GREEN, lw=0.85, fontsize=6.35, body_delta=0.60
    )
    draw_box(
        ax, 0.804, 0.202, 0.178, 0.108,
        "2:4 & 70% Sparsity\nStrong SparseGPT→ALPS",
        fc="white", ec=C_NAVY, lw=0.85, fontsize=6.35, body_delta=0.60
    )
    draw_box(
        ax, 0.804, 0.063, 0.178, 0.108,
        "Physical Slicing\n+19–21% RTX 5090",
        fc="white", ec=C_GREEN, lw=0.85, fontsize=6.35, body_delta=0.60
    )

    plt.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01)
    fig.savefig(FIG_DIR / "fig_method_overview.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Generated fig_method_overview.pdf")


# ==============================================================================
# FIGURE 2: Optimization Geometry (3 panels)
# ==============================================================================
def make_fig_geometry():
    fig, axes = plt.subplots(1, 3, figsize=(7.35, 2.55))

    # --- PANEL (a): 35-Knot Adaptive Convex BCE Cutting Planes + Mean-Logit Parity Inset ---
    ax = axes[0]
    m_grid = np.linspace(-8.0, 8.0, 500)
    ell = np.log1p(np.exp(-m_grid))
    knots = np.array([
        -8.0, -7.2, -6.4, -5.6, -4.9, -4.3, -3.7, -3.2, -2.7, -2.3, -1.95,
        -1.6, -1.3, -1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0,
        1.3, 1.6, 1.95, 2.3, 2.7, 3.2, 3.7, 4.3, 4.9, 5.6, 6.4, 7.2, 8.0,
    ])
    ell_k = np.log1p(np.exp(-knots))
    ell_prime_k = -1.0 / (1.0 + np.exp(knots))

    tangents = ell_k[:, None] + ell_prime_k[:, None] * (m_grid[None, :] - knots[:, None])
    pwl = np.max(tangents, axis=0)

    ax.fill_between(m_grid, pwl, 8.5, color=C_GREEN_BG, alpha=0.85, zorder=1)
    # Plot every 3rd tangent line cleanly for visual clarity
    for r in range(0, len(knots), 3):
        y_tan = tangents[r]
        mask = (y_tan >= -0.35) & (y_tan <= 8.2)
        ax.plot(m_grid[mask], y_tan[mask], color=C_BLUE, alpha=0.35, lw=0.65, linestyle="--", zorder=2)

    ax.plot(m_grid, ell, color=C_NAVY, lw=1.7, zorder=4)
    ax.plot(m_grid, pwl, color=C_GREEN, lw=1.1, linestyle=":", zorder=5)
    ax.scatter(knots[::2], ell_k[::2], color=C_GREEN, s=13, edgecolor="black", lw=0.4, zorder=6)

    # Place Epigraph badge cleanly in lower-right open space (zero overlap with inset!)
    ax.text(3.2, 1.85, "35 adaptive cuts\n(0 bin., err=0.0021)", fontsize=6.3, fontweight="bold",
            color=C_GREEN, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_GREEN, lw=0.65, alpha=0.95), zorder=6)

    ax.set_xlim(-8.0, 8.0)
    ax.set_ylim(-0.35, 8.2)
    ax.set_xlabel(r"(a) Margin $m = \tilde{y}(w^\top h + b)$")
    ax.set_ylabel(r"Log-Loss $\ell(m)$")
    ax.grid(True, alpha=0.22, linestyle="--")

    # Inset: Hard Fairness Linear Slab (Eq. 2) in upper-right corner
    ins = ax.inset_axes([0.43, 0.47, 0.54, 0.50])
    u = np.linspace(-1.4, 1.4, 100)
    d1, d2, eps = 0.8, 0.6, 0.24
    w2_hi = (eps - d1 * u) / d2
    w2_lo = (-eps - d1 * u) / d2
    ins.fill_between(u, w2_lo, w2_hi, color=C_GREEN_BG, alpha=0.92, zorder=1)
    ins.plot(u, w2_hi, color=C_GREEN, lw=0.95, zorder=2)
    ins.plot(u, w2_lo, color=C_GREEN, lw=0.95, zorder=2)
    w_unc = np.array([0.76, 0.54])
    d_vec = np.array([d1, d2])
    w_fair = w_unc - ((d_vec @ w_unc - eps) / (d_vec @ d_vec)) * d_vec
    ins.scatter([w_unc[0]], [w_unc[1]], color=C_RED, s=22, zorder=4)
    ins.scatter([w_fair[0]], [w_fair[1]], color=C_GREEN, marker="*", s=55, edgecolor="black", lw=0.4, zorder=5)
    ins.annotate("", xy=w_fair, xytext=w_unc, arrowprops=dict(arrowstyle="->", color=C_DARK, lw=0.85))
    ins.text(0.76, 0.85, r"$w_{\mathrm{unc}}$", fontsize=6.4, color=C_RED, ha="center", fontweight="bold")
    ins.text(-0.56, -0.78, r"$w^*_{\mathrm{fair}}$", fontsize=6.6, color=C_GREEN, ha="center", fontweight="bold")
    ins.text(-0.08, 0.96, r"$|\Delta\bar{h}^\top w|\leq\varepsilon$", fontsize=6.0, color=C_GREEN, ha="center", fontweight="bold")
    ins.set_xlim(-1.25, 1.25)
    ins.set_ylim(-1.25, 1.25)
    ins.set_xticks([])
    ins.set_yticks([])
    for sp in ins.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor(C_GRAY)
        sp.set_linewidth(0.7)

    # --- PANEL (b): Hessian Ellipses — GPTQ vs. Selective Block-MIQP + Scale Projection ---
    ax = axes[1]
    H_q = np.array([[1.10, 0.96], [0.96, 1.05]])
    w0 = np.array([0.36, -0.75])
    alpha0 = 0.70
    grid_vals = np.array([-1.0, 0.0, 1.0]) * alpha0

    q1_gptq = grid_vals[np.argmin(np.abs(grid_vals - w0[0]))]
    delta1 = q1_gptq - w0[0]
    w2_comp = w0[1] - (H_q[0, 1] / H_q[1, 1]) * delta1
    q2_gptq = grid_vals[np.argmin(np.abs(grid_vals - w2_comp))]
    w_gptq = np.array([q1_gptq, q2_gptq])

    best_e, q_miqp = 1e9, None
    for q1 in [-1, 0, 1]:
        for q2 in [-1, 0, 1]:
            w_cand = alpha0 * np.array([q1, q2])
            e = float((w_cand - w0) @ H_q @ (w_cand - w0))
            if e < best_e:
                best_e, q_miqp = e, np.array([q1, q2], dtype=float)
    w_miqp_raw = alpha0 * q_miqp
    alpha_opt = float((q_miqp @ H_q @ w0) / (q_miqp @ H_q @ q_miqp))
    w_miqp_opt = alpha_opt * q_miqp

    e_gptq = float((w_gptq - w0) @ H_q @ (w_gptq - w0))
    e_miqp_raw = float((w_miqp_raw - w0) @ H_q @ (w_miqp_raw - w0))
    e_miqp_opt = float((w_miqp_opt - w0) @ H_q @ (w_miqp_opt - w0))

    xx, yy = np.meshgrid(np.linspace(-0.85, 0.95, 220), np.linspace(-1.05, 0.85, 220))
    dx, dy = xx - w0[0], yy - w0[1]
    Z = H_q[0, 0] * dx**2 + 2 * H_q[0, 1] * dx * dy + H_q[1, 1] * dy**2

    levels = [e_miqp_opt, e_miqp_raw, e_gptq, e_gptq * 2.1]
    ax.contour(xx, yy, Z, levels=levels, colors=[C_GREEN, C_BLUE, C_RED, "#bdc3c7"],
               linewidths=[1.2, 1.05, 1.15, 0.7], linestyles=["-", "--", "-", ":"], zorder=2)

    GX, GY = np.meshgrid(grid_vals, grid_vals)
    ax.scatter(GX.ravel(), GY.ravel(), color="#7f8c8d", s=18, alpha=0.65, zorder=3)

    t_ray = np.linspace(0.0, 1.28, 40)
    ax.plot(t_ray * q_miqp[0], t_ray * q_miqp[1], color=C_GREEN, lw=0.9, linestyle=":", alpha=0.8, zorder=2)

    ax.scatter([w0[0]], [w0[1]], color=C_DARK, marker="x", s=46, lw=1.6, zorder=6)
    ax.scatter([w_gptq[0]], [w_gptq[1]], color=C_RED, marker="s", s=38, edgecolor="black", lw=0.5, zorder=6)
    ax.scatter([w_miqp_raw[0]], [w_miqp_raw[1]], color=C_BLUE, marker="o", s=38, edgecolor="black", lw=0.5, zorder=6)
    ax.scatter([w_miqp_opt[0]], [w_miqp_opt[1]], color=C_GREEN, marker="*", s=105, edgecolor="black", lw=0.5, zorder=7)

    ax.annotate("", xy=(q1_gptq, w0[1]), xytext=(w0[0], w0[1]),
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.95, ls="--"))
    ax.annotate("", xy=w_gptq, xytext=(q1_gptq, w0[1]),
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.95, ls="--"))
    ax.annotate("", xy=w_miqp_raw, xytext=w_gptq,
                arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.1, connectionstyle="arc3,rad=0.22"))
    ax.annotate("", xy=w_miqp_opt, xytext=w_miqp_raw,
                arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.3))

    ax.annotate(r"$w^0$", w0, xytext=(4, -14), textcoords="offset points", fontsize=7.8, fontweight="bold", color=C_DARK)
    ax.annotate("GPTQ\n(greedy)", w_gptq, xytext=(-3, 22), textcoords="offset points",
                fontsize=6.7, fontweight="bold", color=C_RED, ha="center",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
    ax.annotate("Block-\nMIQP", w_miqp_raw, xytext=(-34, -14), textcoords="offset points",
                fontsize=6.7, fontweight="bold", color=C_BLUE, ha="center")
    ax.annotate(r"MIQP+$\alpha^*$", w_miqp_opt, xytext=(-55, 8), textcoords="offset points",
                fontsize=6.9, fontweight="bold", color=C_GREEN,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.82))

    ax.set_xlim(-0.85, 0.95)
    ax.set_ylim(-1.05, 0.85)
    ax.set_xlabel(r"(b) Weight $w_1$ (PTQ, Eqs. 5–6)")
    ax.set_ylabel(r"Weight $w_2$")
    ax.grid(True, alpha=0.18, linestyle="--")

    # --- PANEL (c): Hessian Ellipses — SparseGPT vs. Bidirectional Masked PCG ---
    ax = axes[2]
    H3 = np.array([
        [1.00, 0.72, 0.68],
        [0.72, 1.00, 0.74],
        [0.68, 0.74, 1.00],
    ])
    w0_3 = np.array([0.20, 0.85, 0.15])
    idx_A = [0, 2]
    H_AA = H3[np.ix_(idx_A, idx_A)]
    rhs_A = H3[idx_A, 1] * w0_3[1]
    w_pcg_A = w0_3[idx_A] + np.linalg.solve(H_AA, rhs_A)
    w_sgpt_A = np.array([w0_3[0], w0_3[2] + (H3[2, 1] / H3[2, 2]) * w0_3[1]])

    def loss3(w1_arr, w3_arr):
        d1 = w1_arr - w0_3[0]
        d2 = -w0_3[1]
        d3 = w3_arr - w0_3[2]
        return (H3[0, 0]*d1**2 + H3[1, 1]*d2**2 + H3[2, 2]*d3**2
                + 2*H3[0, 1]*d1*d2 + 2*H3[0, 2]*d1*d3 + 2*H3[1, 2]*d2*d3)

    e_pcg = float(loss3(w_pcg_A[0], w_pcg_A[1]))
    e_sgpt = float(loss3(w_sgpt_A[0], w_sgpt_A[1]))
    e_wanda = float(loss3(w0_3[0], w0_3[2]))

    x1, x3 = np.meshgrid(np.linspace(-0.05, 1.15, 220), np.linspace(-0.05, 1.15, 220))
    Z3 = loss3(x1, x3)

    lvls = [e_pcg + 0.015, e_sgpt, e_pcg + 0.28, e_wanda]
    ax.contour(x1, x3, Z3, levels=lvls, colors=[C_GREEN, C_RED, "#95a5a6", C_ORANGE],
               linewidths=[1.15, 1.15, 0.75, 0.85], linestyles=["-", "-", ":", "--"], zorder=2)

    ax.axvline(w0_3[0], color=C_RED, linestyle=":", lw=0.95, alpha=0.75, zorder=2)
    ax.text(w0_3[0] - 0.055, 0.50, r"$w_1$ frozen", fontsize=6.5, color=C_RED,
            rotation=90, va="center", ha="center", fontweight="bold")

    ax.scatter([w0_3[0]], [w0_3[2]], color=C_ORANGE, marker="^", s=40, edgecolor="black", lw=0.5, zorder=6)
    ax.scatter([w_sgpt_A[0]], [w_sgpt_A[1]], color=C_RED, marker="s", s=38, edgecolor="black", lw=0.5, zorder=6)
    ax.scatter([w_pcg_A[0]], [w_pcg_A[1]], color=C_GREEN, marker="*", s=102, edgecolor="black", lw=0.5, zorder=7)

    ax.annotate("", xy=w_sgpt_A, xytext=(w0_3[0], w0_3[2]),
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.15))
    ax.annotate("", xy=w_pcg_A, xytext=w_sgpt_A,
                arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.35))

    ax.annotate("Wanda\n(no refit)", (w0_3[0], w0_3[2]), xytext=(11, -10), textcoords="offset points",
                fontsize=6.6, fontweight="bold", color=C_ORANGE)
    ax.annotate("SparseGPT\n(right-only)", w_sgpt_A, xytext=(12, 10), textcoords="offset points",
                fontsize=6.7, fontweight="bold", color=C_RED,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
    ax.annotate("Masked PCG\n(exact min)", w_pcg_A, xytext=(28, -44), textcoords="offset points",
                arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=0.8),
                fontsize=6.8, fontweight="bold", color=C_GREEN, ha="center",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=C_GREEN, lw=0.5, alpha=0.92))

    ax.set_xlim(-0.02, 1.12)
    ax.set_ylim(-0.02, 1.12)
    ax.set_xlabel(r"(c) Active $w_1$ (Sparsity, Eq. 7)")
    ax.set_ylabel(r"Right active $w_3$ ($w_2=0$)")
    ax.grid(True, alpha=0.18, linestyle="--")

    plt.tight_layout(w_pad=1.6)
    fig.savefig(FIG_DIR / "fig_method_geometry.pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("Generated fig_method_geometry.pdf")


# ==============================================================================
# FIGURE 3A (STANDALONE SINGLE-COLUMN): Real Pruned 5-64-64-1 MLP Graph
# ==============================================================================
def _draw_pruned_mlp(ax, W0, W1, W2, sens1, sens2, title_tag, tag_color, edge_color, y_offset=0.0, y_height=0.42):
    ord1 = np.argsort(sens1)[::-1]
    ord2 = np.argsort(sens2)[::-1]
    w0s = W0[ord1, :]
    w1s = W1[ord2, :][:, ord1]
    w2s = W2[:, ord2]
    s1n = sens1[ord1] / (sens1.max() + 1e-12)
    s2n = sens2[ord2] / (sens2.max() + 1e-12)

    in1 = np.abs(w0s).sum(axis=1) > 0
    out2 = np.abs(w2s[0]) > 0
    in2 = ((np.abs(w1s) > 0) @ in1.astype(int)) > 0
    out1 = ((np.abs(w1s).T > 0) @ out2.astype(int)) > 0
    live1 = in1 & out1
    live2 = in2 & out2

    xs = [0.075, 0.36, 0.67, 0.925]
    y_bot = y_offset + 0.058
    y_top = y_offset + y_height - 0.068
    y_in = np.linspace(y_top - 0.032, y_bot + 0.032, 5)
    y_h1 = np.linspace(y_top, y_bot, 64)
    y_h2 = np.linspace(y_top, y_bot, 64)
    y_out = np.array([0.5 * (y_top + y_bot)])

    ax.add_patch(FancyBboxPatch(
        (0.015, y_offset + 0.004), 0.97, y_height - 0.008,
        boxstyle="round,pad=0.0,rounding_size=0.018",
        facecolor="#fbfcfc", edgecolor=tag_color, linewidth=0.95, alpha=0.98, zorder=0
    ))
    ax.text(0.50, y_offset + y_height - 0.032, title_tag,
            ha="center", va="center", fontsize=7.0, fontweight="bold", color=tag_color, zorder=5)

    max0 = max(np.abs(w0s).max(), 1e-6)
    for j in range(64):
        for i in range(5):
            v = abs(w0s[j, i])
            if v > 0:
                a = 0.14 + 0.56 * (v / max0) if live1[j] else 0.06
                lw = 0.28 + 0.62 * (v / max0) if live1[j] else 0.16
                ax.plot([xs[0], xs[1]], [y_in[i], y_h1[j]], color=edge_color if live1[j] else "#bdc3c7",
                        alpha=a, lw=lw, zorder=1)

    max1 = max(np.abs(w1s).max(), 1e-6)
    nz_j, nz_i = np.nonzero(np.abs(w1s) > 0)
    for j, i in zip(nz_j, nz_i):
        v = abs(w1s[j, i])
        is_live = live1[i] and live2[j]
        if is_live:
            ax.plot([xs[1], xs[2]], [y_h1[i], y_h2[j]], color=edge_color,
                    alpha=0.10 + 0.46 * (v / max1), lw=0.24 + 0.54 * (v / max1), zorder=1)
        elif v > 0.45 * max1:
            ax.plot([xs[1], xs[2]], [y_h1[i], y_h2[j]], color="#cbd5e1", alpha=0.14, lw=0.16, zorder=1)

    max2 = max(np.abs(w2s).max(), 1e-6)
    for i in range(64):
        v = abs(w2s[0, i])
        if v > 0:
            is_live = live2[i]
            ax.plot([xs[2], xs[3]], [y_h2[i], y_out[0]], color=edge_color if is_live else "#bdc3c7",
                    alpha=0.25 + 0.68 * (v / max2) if is_live else 0.12,
                    lw=0.40 + 0.90 * (v / max2) if is_live else 0.2, zorder=2)

    ax.scatter(np.full(5, xs[0]), y_in, s=14, color=C_NAVY, edgecolor="black", lw=0.35, zorder=4)
    ax.scatter([xs[3]], y_out, s=19, color=tag_color, edgecolor="black", lw=0.45, zorder=4)

    cmap = plt.cm.viridis
    c1 = [cmap(0.15 + 0.80 * s1n[j]) if live1[j] else "#d5d8dc" for j in range(64)]
    c2 = [cmap(0.15 + 0.80 * s2n[j]) if live2[j] else "#d5d8dc" for j in range(64)]
    ax.scatter(np.full(64, xs[1]), y_h1, s=np.where(live1, 7.5, 2.6), c=c1, linewidths=0, zorder=3)
    ax.scatter(np.full(64, xs[2]), y_h2, s=np.where(live2, 9.0, 2.6), c=c2, linewidths=0, zorder=3)

    sp0 = 100.0 * (W0 == 0).mean()
    sp1 = 100.0 * (W1 == 0).mean()
    sp2 = 100.0 * (W2 == 0).mean()
    ax.text(0.215, y_offset + 0.025, f"L0: {sp0:.0f}%", fontsize=6.4, ha="center", color=C_DARK, fontweight="bold")
    ax.text(0.515, y_offset + 0.025, f"L1: {sp1:.0f}%", fontsize=6.4, ha="center", color=C_DARK, fontweight="bold")
    ax.text(0.805, y_offset + 0.025, f"L2: {sp2:.0f}% ({live2.sum()} live)", fontsize=6.4, ha="center", color=C_DARK, fontweight="bold")


def make_fig_mlp_pruned():
    if not REAL_DATA_PATH.exists():
        print(f"Skipping fig_mlp_pruned.pdf (waiting for {REAL_DATA_PATH})")
        return
    d = np.load(REAL_DATA_PATH)

    fig, ax = plt.subplots(figsize=(3.55, 3.25))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Clean layer headers along top
    for xpos, lbl in [(0.075, "In (5)"), (0.36, "Hidden 1 (64)"), (0.67, "Hidden 2 (64)"), (0.925, "Out")]:
        ax.text(xpos, 0.985, lbl, ha="center", va="top", fontsize=6.8, fontweight="bold", color=C_GRAY)

    _draw_pruned_mlp(
        ax, d["W0_mag"], d["W1_mag"], d["W2_mag"], d["sens1"], d["sens2"],
        title_tag=f"MagPrune (79.4% sparse): L0 severed → MAE {float(d['mag_mae']):.2f}",
        tag_color=C_RED, edge_color=C_RED, y_offset=0.525, y_height=0.425
    )
    _draw_pruned_mlp(
        ax, d["W0_mip"], d["W1_mip"], d["W2_mip"], d["sens1"], d["sens2"],
        title_tag=f"Ours SensMIP (79.4% sparse): L0 intact → MAE {float(d['mip_mae']):.2f}",
        tag_color=C_GREEN, edge_color=C_GREEN, y_offset=0.075, y_height=0.425
    )

    # Compact horizontal colorbar at bottom explaining node gradient sensitivity color
    cax = fig.add_axes([0.24, 0.032, 0.52, 0.024])
    grad_bar = np.linspace(0.15, 0.95, 128).reshape(1, -1)
    cax.imshow(grad_bar, aspect="auto", cmap=plt.cm.viridis, vmin=0.0, vmax=1.0)
    cax.set_yticks([])
    cax.set_xticks([0, 64, 127])
    cax.set_xticklabels(["Low", r"Live neuron $|\partial\mathcal{L}/\partial h|$", "High"], fontsize=6.6)
    cax.tick_params(length=0, pad=2)
    for sp in cax.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor(C_GRAY)
        sp.set_linewidth(0.5)

    plt.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.07)
    fig.savefig(FIG_DIR / "fig_mlp_pruned.pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Generated fig_mlp_pruned.pdf")


# ==============================================================================
# FIGURE 3B (CLEAN 2-PANEL LLM STRUCTURED METHOD): Real Gram Matrix + Physical Slicing
# ==============================================================================
def make_fig_llm_struct_method():
    if not REAL_DATA_PATH.exists():
        print(f"Skipping fig_llm_struct_method.pdf (waiting for {REAL_DATA_PATH})")
        return
    d = np.load(REAL_DATA_PATH)
    M_layer = d["M_layer"]
    drop_sg = d["drop_shortgpt"]
    drop_mip = d["drop_mip"]

    fig = plt.figure(figsize=(6.95, 2.75))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.15], wspace=0.26)

    # --- Panel (a): Real Qwen2.5-3B 36x36 Residual Gram Correlation Matrix ---
    ax_a = fig.add_subplot(gs[0, 0])
    diag_sqrt = np.sqrt(np.maximum(np.diag(M_layer), 1e-12))
    C_corr = M_layer / np.outer(diag_sqrt, diag_sqrt)
    im = ax_a.imshow(C_corr, cmap="RdBu_r", vmin=-0.5, vmax=1.0, origin="upper", aspect="equal")
    cbar = fig.colorbar(im, ax=ax_a, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=6.8)
    cbar.set_label(r"Cos. $\langle\Delta_a,\Delta_b\rangle$", fontsize=7.4)

    for l_sg in drop_sg:
        ax_a.scatter([l_sg], [-1.5], marker="v", color=C_RED, s=18, clip_on=False, zorder=5)
    for l_mi in drop_mip:
        ax_a.scatter([-1.5], [l_mi], marker=">", color=C_GREEN, s=18, clip_on=False, zorder=5)

    ax_a.annotate("ShortGPT drops L2\n(13.39 WT2 / 19.78 C4)", xy=(2, 2), xytext=(9.5, 5.5),
                  arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.95),
                  fontsize=6.3, fontweight="bold", color=C_RED,
                  bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=C_RED, lw=0.55, alpha=0.94))
    rect_mip = patches.Rectangle((16.5, 16.5), 7, 7, linewidth=1.45, edgecolor=C_GREEN, facecolor="none", zorder=6)
    ax_a.add_patch(rect_mip)
    ax_a.text(20.0, 29.8, "Layer-MIQP [17–23] (Gap 0.00%)\n12.62 WT2 / 18.48 C4 ($p_{\\mathrm{MBB}}{=}2\\mathrm{e-}4$)", fontsize=6.1, fontweight="bold",
              color=C_GREEN, ha="center",
              bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=C_GREEN, lw=0.55, alpha=0.94))

    ax_a.set_xlim(-0.5, 35.5)
    ax_a.set_ylim(35.5, -0.5)
    ax_a.set_xticks([0, 6, 12, 18, 24, 30, 35])
    ax_a.set_yticks([0, 6, 12, 18, 24, 30, 35])
    ax_a.set_xlabel(r"(a) Real Qwen2.5-3B $36{\times}36$ residual Gram $M^{\mathrm{lyr}}$", fontsize=8.2)
    ax_a.set_ylabel("Transformer layer index $a$", fontsize=8.0)

    # --- Panel (b): Clean Spacious Physical MLP Slicing Schematic ---
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.set_xlim(0, 1)
    ax_b.set_ylim(0, 1)
    ax_b.axis("off")

    kept_flags = [1, 0, 1, 1, 0, 1]
    betas = [1.08, 0.0, 1.15, 0.96, 0.0, 1.12]
    y_gate, y_down = 0.67, 0.30
    bh = 0.175
    bw = 0.112
    x0 = 0.24

    ax_b.text(0.54, 0.94, r"Exact Gram-MIQP ($G=64$ blocks): $\pi_g \in \{0,1\},\; \beta_g^* \geq 0$",
              ha="center", va="center", fontsize=7.4, fontweight="bold", color=C_NAVY)

    ax_b.text(0.215, y_gate + bh/2, "gate /\nup proj", fontsize=6.6, fontweight="bold", color=C_DARK, ha="right", va="center")
    ax_b.text(0.215, y_down + bh/2, "down proj\n(rescaled)", fontsize=6.6, fontweight="bold", color=C_DARK, ha="right", va="center")

    for i, (k, bt) in enumerate(zip(kept_flags, betas)):
        xi = x0 + i * (bw + 0.012)
        fc_g = C_BLUE_BG if k else C_RED_BG
        ec_g = C_BLUE if k else C_RED
        ls_g = "-" if k else ":"
        ax_b.add_patch(patches.Rectangle((xi, y_gate), bw, bh, fc=fc_g, ec=ec_g, lw=0.9, ls=ls_g))
        fc_d = C_GREEN_BG if k else C_RED_BG
        ec_d = C_GREEN if k else C_RED
        ax_b.add_patch(patches.Rectangle((xi, y_down), bw, bh, fc=fc_d, ec=ec_d, lw=0.9, ls=ls_g))
        if k:
            ax_b.text(xi + bw/2, y_gate + bh/2, r"$\pi=1$", fontsize=6.4, ha="center", va="center", color=C_NAVY, fontweight="bold")
            ax_b.text(xi + bw/2, y_down + bh/2, f"{bt:.2f}", fontsize=6.5, ha="center", va="center", color=C_GREEN, fontweight="bold")
        else:
            ax_b.plot([xi, xi + bw], [y_gate, y_gate + bh], color=C_RED, lw=0.9, alpha=0.85)
            ax_b.plot([xi, xi + bw], [y_down, y_down + bh], color=C_RED, lw=0.9, alpha=0.85)

    # Clean vertical arrows on kept blocks + crisp white badge in center (zero text/arrow collision!)
    for idx_k in [0, 5]:
        cx = x0 + idx_k * (bw + 0.012) + bw / 2.0
        draw_arrow(ax_b, cx, y_gate - 0.012, cx, y_down + bh + 0.012, color=C_GREEN, lw=1.15)
    ax_b.text(0.60, 0.57, r"Physically slice $-35\%$ cols & fold $\beta_g^*$ into $W_{\mathrm{down}}$",
              ha="center", va="center", fontsize=6.4, fontweight="bold", color=C_GREEN,
              bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#a9dfbf", lw=0.65), zorder=6)

    draw_box(
        ax_b, 0.03, 0.025, 0.95, 0.195,
        "Isolated RTX 5090 Bench (Qwen2.5-3B, 35% MLP, w=7224)\n27.9 → 23.4 ms (+19%) | Peak VRAM: 6.01 → 4.35 GB (−28%)",
        fc=C_GREEN_BG, ec=C_GREEN, lw=0.95, fontsize=5.95, body_delta=0.30
    )
    ax_b.text(0.51, -0.055, "(b) Physically sliced MLP projections (zero kernel overhead)",
              ha="center", va="top", fontsize=8.2, color=C_DARK)

    plt.subplots_adjust(left=0.07, right=0.99, top=0.94, bottom=0.14)
    fig.savefig(FIG_DIR / "fig_llm_struct_method.pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("Generated fig_llm_struct_method.pdf")


# ==============================================================================
# FIGURE A1 (APPENDIX): McCormick Envelope Slack (3D) + Monolithic vs BCD Gap Collapse
# ==============================================================================
def make_fig_mccormick():
    fig = plt.figure(figsize=(7.2, 2.85))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.02, 1.15], wspace=0.22)

    # Panel (a): 3D Bilinear Surface vs McCormick Envelope
    ax1 = fig.add_subplot(gs[0, 0], projection="3d")
    wL, wU = -1.0, 1.0
    hL, hU = 0.0, 2.0
    W, H = np.meshgrid(np.linspace(wL, wU, 26), np.linspace(hL, hU, 26))
    Theta = W * H
    L_env = np.maximum(wL * H + hL * W - wL * hL, wU * H + hU * W - wU * hU)
    U_env = np.minimum(wU * H + hL * W - wU * hL, wL * H + hU * W - wL * hU)

    ax1.plot_surface(W, H, Theta, color=C_NAVY, alpha=0.86, linewidth=0.18, edgecolor="#154360", shade=True)
    ax1.plot_wireframe(W, H, U_env, color=C_RED, rstride=4, cstride=4, lw=0.6, alpha=0.72)
    ax1.plot_wireframe(W, H, L_env, color=C_ORANGE, rstride=4, cstride=4, lw=0.6, alpha=0.72)

    wm, hm = 0.5 * (wL + wU), 0.5 * (hL + hU)
    tm = wm * hm
    slack = 0.25 * (wU - wL) * (hU - hL)
    ax1.plot([wm, wm], [hm, hm], [tm - slack, tm + slack], color=C_GREEN, lw=2.3, zorder=10)
    ax1.scatter([wm, wm, wm], [hm, hm, hm], [tm - slack, tm, tm + slack],
                color=[C_ORANGE, C_DARK, C_RED], s=22, zorder=11)

    # Clean 2D annotation in axes coordinates so it never collides with 3D wireframe
    ax1.text2D(0.76, 0.84, r"Max slack $\frac{1}{2}\Delta w\Delta h$",
               transform=ax1.transAxes, fontsize=7.0, fontweight="bold", color=C_RED, ha="center",
               bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=C_RED, lw=0.6, alpha=0.94))

    ax1.set_xlabel(r"Weight $w$", labelpad=2, fontsize=7.8)
    ax1.set_ylabel(r"Activation $h$", labelpad=2, fontsize=7.8)
    ax1.set_zlabel(r"$\theta = wh$", labelpad=0, fontsize=7.8)
    ax1.view_init(elev=23, azim=-50)
    ax1.tick_params(labelsize=6.6, pad=0)
    ax1.text2D(0.50, -0.08, "(a) Bilinear surface vs. McCormick polytope",
               transform=ax1.transAxes, ha="center", va="top", fontsize=8.3, color=C_DARK)

    # Panel (b): Empirical Diagnostic Progression on Possum (Table 6)
    ax2 = fig.add_subplot(gs[0, 1])
    stages = [
        "Original\nMIQCP\n(21.8k)",
        "Fixed+$L_1$\nMIQCP\n(21.8k)",
        "BCD L0\n(0 QCs)",
        "BCD L1\n(0 QCs)",
        "BCD Out\n(0 QCs,\n0 bin.)",
    ]
    gaps = [100.0, 67.79, 8.71, 0.0056, 0.0001]
    cols = [C_RED, C_ORANGE, C_BLUE, C_GREEN, C_GREEN]
    bars = ax2.bar(stages, gaps, color=cols, width=0.55, edgecolor="black", linewidth=0.6)
    ax2.set_ylabel("MIP Optimality Gap %, ↓")
    ax2.set_ylim(0, 118)
    ax2.tick_params(axis="x", labelsize=7.1)
    ax2.set_xlabel("(b) Gap collapse via bilinear elimination (Possum)", fontsize=8.3)
    ax2.grid(True, axis="y", alpha=0.25, linestyle="--")
    for b, g in zip(bars, gaps):
        lbl = "0.000%" if g < 0.001 else (f"{g:.4f}%" if g < 0.1 else f"{g:.1f}%")
        ax2.text(b.get_x() + b.get_width() / 2.0, g + 2.5, lbl,
                 ha="center", va="bottom", fontsize=7.1, fontweight="bold",
                 color=C_GREEN if g < 0.1 else C_DARK)

    ax2.annotate(
        "Eliminating all 21,760 QCs\ncollapses gap: 100% → 0.0056%",
        xy=(3.0, 12.0), xytext=(2.85, 68.0),
        arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.1),
        fontsize=6.9, fontweight="bold", color=C_GREEN, ha="center",
        bbox=dict(boxstyle="round,pad=0.25", fc=C_GREEN_BG, ec=C_GREEN, lw=0.65)
    )

    plt.subplots_adjust(left=0.02, right=0.98, top=0.96, bottom=0.20)
    fig.savefig(FIG_DIR / "fig_app_mccormick.pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("Generated fig_app_mccormick.pdf")


if __name__ == "__main__":
    make_fig_overview()
    make_fig_geometry()
    make_fig_mccormick()
    make_fig_mlp_pruned()
    make_fig_llm_struct_method()
