#!/usr/bin/env python3
"""
Phase 1.1 Fairness Trade-Off Curve Audit (Astra Critique):
Sweeps the hard empirical mean-logit parity slab eps in {0.005, 0.02, 0.05, 0.10, 0.25, 0.50, 1.0}
using our 35-knot Convex BCE LP on FROZEN hidden features vs. PyTorch Soft Penalty lambda sweep
on the EXACT SAME frozen hidden features (5 paired seeds) on Churn_Modelling (10k rows)!
Saves full Pareto frontier to cpp_version/results_fairness_curve.json.
"""

import json
import time
from pathlib import Path
import gurobipy as gp
from gurobipy import GRB
import numpy as np
import pandas as pd
import torch
import torch.nn as nn


# 35 verified adaptive BCE knots on [-8, +8] (max_err = 0.002086 < 0.0025)
BCE_KNOTS = np.array([
    -8.0, -7.2, -6.4, -5.6, -4.9, -4.3, -3.7, -3.2, -2.7, -2.3, -1.95,
    -1.6, -1.3, -1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0,
    1.3, 1.6, 1.95, 2.3, 2.7, 3.2, 3.7, 4.3, 4.9, 5.6, 6.4, 7.2, 8.0,
], dtype=np.float64)


def load_churn():
    df = pd.read_csv("/home/kaiky/ann-ip/data/Churn_Modelling.csv")
    # Match C++ loader features exactly
    gender = (df["Gender"] == "Male").astype(np.float32).values
    geo_fr = (df["Geography"] == "France").astype(np.float32).values
    geo_ge = (df["Geography"] == "Germany").astype(np.float32).values
    X = np.column_stack([
        df["CreditScore"].values, gender, df["Age"].values, df["Tenure"].values,
        df["Balance"].values, df["NumOfProducts"].values, df["HasCrCard"].values,
        df["IsActiveMember"].values, df["EstimatedSalary"].values, geo_fr, geo_ge
    ]).astype(np.float32)
    y = df["Exited"].values.astype(np.float32)
    return X, y, gender


def compute_metrics(logits: np.ndarray, y: np.ndarray, g: np.ndarray):
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
    preds = (probs >= 0.5).astype(np.float32)
    acc = 100.0 * float((preds == y).mean())
    tp = float(((preds == 1) & (y == 1)).sum())
    fp = float(((preds == 1) & (y == 0)).sum())
    fn = float(((preds == 0) & (y == 1)).sum())
    f1 = 100.0 * (2 * tp / max(2 * tp + fp + fn, 1.0))
    pred_disp = 100.0 * abs(float(preds[g == 1].mean()) - float(preds[g == 0].mean()))
    prob_disp = 100.0 * abs(float(probs[g == 1].mean()) - float(probs[g == 0].mean()))
    logit_disp = abs(float(logits[g == 1].mean()) - float(logits[g == 0].mean()))
    return {"acc": acc, "f1": f1, "pred_disp": pred_disp, "prob_disp": prob_disp, "logit_disp": logit_disp}


def solve_hard_fair_lp(H_tr, y_tr, g_tr, eps_fair, l1_reg=1e-4):
    n, d = H_tr.shape
    yt = np.where(y_tr > 0.5, 1.0, -1.0)
    dh = H_tr[g_tr == 1].mean(axis=0) - H_tr[g_tr == 0].mean(axis=0)

    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.setParam("Threads", 8)
    env.start()
    m = gp.Model(env=env)
    wb = m.addMVar(d + 1, lb=-10.0, ub=10.0, name="wb")
    w = wb[:d]
    u = m.addMVar(d, lb=0.0, name="u")
    z = m.addMVar(n, lb=0.0, name="z")

    m.addConstr(u >= w)
    m.addConstr(u >= -w)

    # Exact 35-knot convex outer approximation of BCE: z_k >= ell(t) + ell'(t)*(yt_k*(h_k^T w + b) - t)
    A_hb = np.column_stack([yt[:, None] * H_tr, yt])  # [n, d+1]
    for t in BCE_KNOTS:
        ell_t = float(np.log1p(np.exp(-t)))
        d_ell = float(-1.0 / (1.0 + np.exp(t)))
        rhs = np.full(n, ell_t - d_ell * t, dtype=np.float64)
        m.addConstr(z - (d_ell * A_hb) @ wb >= rhs)

    if eps_fair is not None:
        m.addConstr(dh @ w <= eps_fair)
        m.addConstr(dh @ w >= -eps_fair)

    m.setObjective((1.0 / n) * z.sum() + l1_reg * u.sum(), GRB.MINIMIZE)
    m.optimize()
    wb_sol = wb.X.copy()
    w_sol, b_sol = wb_sol[:d], float(wb_sol[d])
    m.dispose()
    env.dispose()
    return w_sol, b_sol


def solve_soft_penalty_frozen(H_tr, y_tr, g_tr, lam_soft, l1_reg=1e-4, steps=1500):
    """Optimize SAME linear head on EXACT SAME frozen features with PyTorch soft demographic-parity penalty."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    H_t = torch.from_numpy(H_tr).to(dev, dtype=torch.float32)
    y_t = torch.from_numpy(y_tr).to(dev, dtype=torch.float32)
    g1 = torch.from_numpy(g_tr == 1).to(dev)
    g0 = torch.from_numpy(g_tr == 0).to(dev)

    head = nn.Linear(H_tr.shape[1], 1).to(dev)
    opt = torch.optim.Adam(head.parameters(), lr=0.03)
    bce = nn.BCEWithLogitsLoss()
    for _ in range(steps):
        opt.zero_grad()
        logits = head(H_t).squeeze(1)
        probs = torch.sigmoid(logits)
        loss = bce(logits, y_t) + l1_reg * head.weight.abs().sum()
        if lam_soft > 0:
            loss = loss + lam_soft * (probs[g1].mean() - probs[g0].mean()).pow(2)
        loss.backward()
        opt.step()
    w_sol = head.weight.detach().cpu().numpy().ravel().astype(np.float64)
    b_sol = float(head.bias.detach().cpu().item())
    return w_sol, b_sol


def main():
    X, y, g = load_churn()
    seeds = [42, 43, 44, 45, 46]
    eps_grid = [None, 1.0, 0.50, 0.25, 0.10, 0.05, 0.02, 0.005]
    lam_grid = [0.0, 0.1, 0.5, 2.0, 5.0, 15.0, 50.0, 150.0]

    lp_curve = {str(e): [] for e in eps_grid}
    soft_curve = {str(l): [] for l in lam_grid}

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for sd in seeds:
        rng = np.random.default_rng(sd)
        perm = rng.permutation(len(y))
        n_tr = int(0.8 * len(y))
        tr_idx, te_idx = perm[:n_tr], perm[n_tr:]
        mu = X[tr_idx].mean(axis=0)
        std = X[tr_idx].std(axis=0) + 1e-6
        X_tr = (X[tr_idx] - mu) / std
        X_te = (X[te_idx] - mu) / std
        y_tr, y_te = y[tr_idx], y[te_idx]
        g_tr, g_te = g[tr_idx], g[te_idx]

        # Train shared 11-32-32-1 MLP backbone
        torch.manual_seed(sd)
        net = nn.Sequential(
            nn.Linear(11, 32), nn.ReLU(),
            nn.Linear(32, 32), nn.ReLU(),
            nn.Linear(32, 1),
        ).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
        bce = nn.BCEWithLogitsLoss()
        Xt = torch.from_numpy(X_tr).to(dev)
        yt = torch.from_numpy(y_tr).to(dev)
        for _ in range(180):
            opt.zero_grad()
            loss = bce(net(Xt).squeeze(1), yt)
            loss.backward()
            opt.step()

        # Extract FROZEN hidden features for BOTH LP and Soft Penalty (100% apple-to-apple!)
        with torch.no_grad():
            H_tr = net[:4](Xt).cpu().numpy().astype(np.float64)
            H_te = net[:4](torch.from_numpy(X_te).to(dev)).cpu().numpy().astype(np.float64)

        for e in eps_grid:
            w, b = solve_hard_fair_lp(H_tr, y_tr, g_tr, e)
            m_tr = compute_metrics(H_tr @ w + b, y_tr, g_tr)
            m_te = compute_metrics(H_te @ w + b, y_te, g_te)
            lp_curve[str(e)].append({"train_logit_disp": m_tr["logit_disp"], **m_te})

        for l in lam_grid:
            w, b = solve_soft_penalty_frozen(H_tr, y_tr, g_tr, l)
            m_tr = compute_metrics(H_tr @ w + b, y_tr, g_tr)
            m_te = compute_metrics(H_te @ w + b, y_te, g_te)
            soft_curve[str(l)].append({"train_logit_disp": m_tr["logit_disp"], **m_te})
        print(f"Finished seed {sd}")

    def agg(d):
        out = {}
        for k, rows in d.items():
            out[k] = {m: float(np.mean([r[m] for r in rows])) for m in rows[0]}
            out[k].update({f"{m}_std": float(np.std([r[m] for r in rows])) for m in rows[0]})
        return out

    res = {"seeds": seeds, "hard_mean_logit_lp": agg(lp_curve), "soft_prob_penalty_frozen": agg(soft_curve)}
    out_p = Path("/home/kaiky/ann-ip/cpp_version/results_fairness_curve.json")
    out_p.write_text(json.dumps(res, indent=2))
    print("\n=== HARD MEAN-LOGIT PARITY LP (35-KNOT BCE, FROZEN FEATURES) ===")
    for k, v in res["hard_mean_logit_lp"].items():
        print(f"  eps={k:5s} | TrainLogitDisp={v['train_logit_disp']:.4f} | TestPredDisp={v['pred_disp']:.2f}% | TestProbDisp={v['prob_disp']:.2f}% | Acc={v['acc']:.2f}% | F1={v['f1']:.2f}%")
    print("\n=== SOFT PROB-PARITY PENALTY (EXACT SAME FROZEN FEATURES) ===")
    for k, v in res["soft_prob_penalty_frozen"].items():
        print(f"  lam={k:5s} | TrainLogitDisp={v['train_logit_disp']:.4f} | TestPredDisp={v['pred_disp']:.2f}% | TestProbDisp={v['prob_disp']:.2f}% | Acc={v['acc']:.2f}% | F1={v['f1']:.2f}%")


if __name__ == "__main__":
    main()
