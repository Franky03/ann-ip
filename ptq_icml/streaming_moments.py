"""
Numerically-Stable O(d_out) Streaming Paired Moments & Exact Centered Signal-Gain Family (Phase 3).

Implements:
  1. StreamingPairMoments (Chan / Welford parallel batch update in FP64):
       Stores ONLY 5 FP64 vectors of size d_out (40 * d_out bytes persistent state:
       320 KiB at d_out=8192 vs 512 MiB for d_in x d_in Sigma!).
       Computes exact population (divisor N) moments:
         mu_y = E[y], mu_z = E[z], A = Var(y), B = Var(z), C = Cov(y, z).
       Avoids catastrophic cancellation of E[y^2] - E[y]^2.

  2. Exact Centered Signal-Gain Family (Deliverable #8):
       gamma(p) = (sigma_y / sigma_z) * rho^(-p) = sqrt(A / B) * rho^(-p),
       where rho = C / sqrt(A * B), a = C / A = rho * (sigma_z / sigma_y),
       so corrected functional gain is a_corr(p) = gamma(p) * a = rho^(1 - p):
         - p = -1 : Centered MSE-optimal      gamma_MSE = C / B         (a_corr = rho^2)
         - p =  0 : Centered Variance (ER)    gamma_ER  = sqrt(A / B)   (a_corr = rho)
         - p =  1 : Centered Unit-Gain (CSUR) gamma_SUR = A / C         (a_corr = 1.0)
       Exact identities:
         gamma_ER^2 == gamma_MSE * gamma_SUR
         R_SUR / R_MSE == 1 / rho^2
         R_ER  / R_MSE == 2 / (1 + rho)
         E[(gamma*z + delta - y)^2] == (A - 2*gamma*C + gamma^2*B) + (gamma*mu_z + delta - mu_y)^2

  3. Exact Optimal Bias Correction (Deliverable #1):
       delta*(gamma) = mu_y - gamma * mu_z, applied strictly WITHOUT rescaling native bias b_orig:
         out = gamma * (x @ Q^T) + b_orig + delta.

  4. Exact Per-Channel Diagnostics (Deliverable #7 + User Adjustment #3):
       - Noise-to-signal ratio (1 - rho^2) / rho^2 = rho^(-2) - 1
       - Centered MSE R_centered and DC mean error R_DC = (gamma*mu_z + delta - mu_y)^2
       - Explicit degenerate-channel policy & NaN/Inf/Cauchy-Schwarz integrity guards.
"""

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch


def atomic_write_json(path: Path, obj: Dict) -> None:
    """Crash-safe atomic JSON writer with fsync on file and parent directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, sort_keys=True, indent=2, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        dir_fd = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


class StreamingPairMoments:
    """
    Vectorized Chan/Welford parallel paired-moment accumulator in FP64.
    Persistent state: 5 FP64 vectors of length d_out = 40 * d_out bytes (O(d_out)!).
    """

    def __init__(self, d_out: int, device: torch.device | str = "cuda"):
        self.d_out = int(d_out)
        self.device = torch.device(device)
        self.n: int = 0
        self.my = torch.zeros(self.d_out, device=self.device, dtype=torch.float64)
        self.mz = torch.zeros(self.d_out, device=self.device, dtype=torch.float64)
        self.myy = torch.zeros(self.d_out, device=self.device, dtype=torch.float64)
        self.mzz = torch.zeros(self.d_out, device=self.device, dtype=torch.float64)
        self.myz = torch.zeros(self.d_out, device=self.device, dtype=torch.float64)

    @property
    def persistent_state_bytes(self) -> int:
        return int(
            self.my.numel() * self.my.element_size()
            + self.mz.numel() * self.mz.element_size()
            + self.myy.numel() * self.myy.element_size()
            + self.mzz.numel() * self.mzz.element_size()
            + self.myz.numel() * self.myz.element_size()
        )

    @torch.no_grad()
    def update(self, y: torch.Tensor, z: torch.Tensor) -> None:
        if y.shape != z.shape:
            raise ValueError(f"Incompatible paired output shapes: {y.shape} vs {z.shape}")
        if y.shape[-1] != self.d_out:
            raise ValueError(f"Unexpected output dim {y.shape[-1]} != {self.d_out}")

        y64 = y.reshape(-1, self.d_out).to(device=self.device, dtype=torch.float64)
        z64 = z.reshape(-1, self.d_out).to(device=self.device, dtype=torch.float64)
        m = int(y64.shape[0])
        if m == 0:
            return

        by = y64.mean(dim=0)
        bz = z64.mean(dim=0)
        yc = y64 - by
        zc = z64 - bz

        syy = (yc * yc).sum(dim=0)
        szz = (zc * zc).sum(dim=0)
        syz = (yc * zc).sum(dim=0)

        self.merge_stats(m, by, bz, syy, szz, syz)

    @torch.no_grad()
    def merge_stats(
        self,
        m: int,
        by: torch.Tensor,
        bz: torch.Tensor,
        syy: torch.Tensor,
        szz: torch.Tensor,
        syz: torch.Tensor,
    ) -> None:
        if m == 0:
            return
        n = self.n
        if n == 0:
            self.my.copy_(by)
            self.mz.copy_(bz)
            self.myy.copy_(syy)
            self.mzz.copy_(szz)
            self.myz.copy_(syz)
            self.n = m
            return

        total = n + m
        dy = by - self.my
        dz = bz - self.mz
        f = (float(n) * float(m)) / float(total)

        self.myy.add_(syy + f * (dy * dy))
        self.mzz.add_(szz + f * (dz * dz))
        self.myz.add_(syz + f * (dy * dz))
        self.my.add_(dy * (float(m) / float(total)))
        self.mz.add_(dz * (float(m) / float(total)))
        self.n = total

    @torch.no_grad()
    def merge(self, other: "StreamingPairMoments") -> None:
        if other.d_out != self.d_out:
            raise ValueError("Dimension mismatch in merge")
        self.merge_stats(
            other.n,
            other.my.to(self.device),
            other.mz.to(self.device),
            other.myy.to(self.device),
            other.mzz.to(self.device),
            other.myz.to(self.device),
        )

    @torch.no_grad()
    def finalize(self, cs_tol: float = 1e-7) -> Dict[str, torch.Tensor | int]:
        if self.n < 2:
            raise ValueError(f"Insufficient samples for centered moments: n={self.n}")
        inv_n = 1.0 / float(self.n)
        A = self.myy * inv_n
        B = self.mzz * inv_n
        C = self.myz * inv_n

        # Strict finiteness & Cauchy-Schwarz integrity checks
        for name, t in (("mu_y", self.my), ("mu_z", self.mz), ("A", A), ("B", B), ("C", C)):
            if not torch.isfinite(t).all():
                raise FloatingPointError(f"Non-finite values in finalized moment `{name}`")

        # Clamp tiny negative rounding noise on variances only within numerical tolerance
        if (A < -1e-12 * A.abs().max().clamp(min=1.0)).any() or (B < -1e-12 * B.abs().max().clamp(min=1.0)).any():
            raise FloatingPointError("Significantly negative variance detected in StreamingPairMoments")
        A = A.clamp(min=0.0)
        B = B.clamp(min=0.0)

        # Cauchy-Schwarz check: |C| <= sqrt(A*B) * (1 + cs_tol)
        denom = torch.sqrt(A * B)
        pos = denom > 0.0
        if pos.any():
            ratio = (C[pos].abs() / denom[pos]).max().item()
            if ratio > 1.0 + cs_tol:
                raise FloatingPointError(f"Cauchy-Schwarz violation: max |C|/sqrt(AB) = {ratio:.12f}")

        return {
            "n": self.n,
            "mu_y": self.my.clone(),
            "mu_z": self.mz.clone(),
            "A": A,
            "B": B,
            "C": C,
            "persistent_bytes": self.persistent_state_bytes,
        }


@torch.no_grad()
def compute_gain_family(
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    p: float = 1.0,
    rel_var_eps: float = 1e-12,
    min_rho: float = 1e-6,
    clamp_range: Optional[Tuple[float, float]] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Computes exact centered signal-gain family:
        gamma(p) = (sigma_y / sigma_z) * rho^(-p) = sqrt(A / B) * rho^(-p)
    Uses exact closed forms at p in {-1, 0, 1} and log-space formula otherwise:
        log gamma(p) = 0.5 * (log A - log B) - p * log rho.

    Degenerate policy (explicitly tracked & returned):
      valid iff (A > rel_var_eps * mean(A)) & (B > rel_var_eps * mean(B)) & (C > min_rho * sqrt(A * B)).
      Degenerate channels (including rho=0 with +1e-14 FP rounding dust!) fall back to gamma = 1.0.
    """
    A64 = A.to(torch.float64)
    B64 = B.to(torch.float64)
    C64 = C.to(torch.float64)

    a_thr = max(float(A64.mean().item()) * rel_var_eps, 1e-30)
    b_thr = max(float(B64.mean().item()) * rel_var_eps, 1e-30)
    ab_sqrt = torch.sqrt((A64 * B64).clamp(min=0.0))
    valid = (A64 > a_thr) & (B64 > b_thr) & (C64 > min_rho * ab_sqrt)

    gamma = torch.ones_like(A64)
    if valid.any():
        Av = A64[valid]
        Bv = B64[valid]
        Cv = C64[valid]
        if abs(p - (-1.0)) < 1e-12:
            gv = Cv / Bv
        elif abs(p) < 1e-12:
            gv = torch.sqrt(Av / Bv)
        elif abs(p - 1.0) < 1e-12:
            gv = Av / Cv
        else:
            rho_v = (Cv / torch.sqrt(Av * Bv)).clamp(min=1e-15, max=1.0)
            gv = torch.exp(0.5 * (torch.log(Av) - torch.log(Bv)) - float(p) * torch.log(rho_v))
        gamma[valid] = gv

    if not torch.isfinite(gamma).all():
        raise FloatingPointError(f"Non-finite gamma computed at p={p}")

    n_tot = int(A64.numel())
    n_deg = int((~valid).sum().item())
    n_c_le0 = int((C64 <= 0.0).sum().item())
    n_clamped = 0
    if clamp_range is not None:
        lo, hi = clamp_range
        n_clamped = int(((gamma < lo) | (gamma > hi)).sum().item())
        gamma = gamma.clamp(lo, hi)

    stats = {
        "n_channels": n_tot,
        "n_degenerate": n_deg,
        "n_cov_le_0": n_c_le0,
        "n_clamped": n_clamped,
        "frac_degenerate": float(n_deg / max(1, n_tot)),
        "frac_cov_le_0": float(n_c_le0 / max(1, n_tot)),
        "frac_clamped": float(n_clamped / max(1, n_tot)),
    }
    return gamma, stats


@torch.no_grad()
def compute_optimal_bias(
    mu_y: torch.Tensor,
    mu_z: torch.Tensor,
    gamma: torch.Tensor,
) -> torch.Tensor:
    """Optimal additive DC correction delta*(gamma) = mu_y - gamma * mu_z."""
    return mu_y.to(torch.float64) - gamma.to(torch.float64) * mu_z.to(torch.float64)


@torch.no_grad()
def decompose_channel_errors(
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    mu_y: torch.Tensor,
    mu_z: torch.Tensor,
    gamma: torch.Tensor,
    delta: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """
    Exact per-channel error decomposition & signal/noise quantities:
      R_centered = A - 2*gamma*C + gamma^2*B
      R_dc       = (gamma*mu_z + delta - mu_y)^2
      R_total    = R_centered + R_dc == E[(gamma*z + delta - y)^2]
      rho        = C / sqrt(A*B)
      a_base     = C / A  (base functional gain)
      a_corr     = gamma * (C / A)
      k_ratio    = sqrt(B / A)
      nsr        = (1 - rho^2) / rho^2  (noise-to-signal ratio!)
    """
    A64, B64, C64 = A.to(torch.float64), B.to(torch.float64), C.to(torch.float64)
    my64, mz64 = mu_y.to(torch.float64), mu_z.to(torch.float64)
    g64 = gamma.to(torch.float64)
    d64 = torch.zeros_like(g64) if delta is None else delta.to(torch.float64)

    R_centered = (A64 - 2.0 * g64 * C64 + (g64 * g64) * B64).clamp(min=0.0)
    R_dc = (g64 * mz64 + d64 - my64).square()
    R_total = R_centered + R_dc

    denom_ab = torch.sqrt((A64 * B64).clamp(min=1e-30))
    rho = (C64 / denom_ab).clamp(-1.0, 1.0)
    rho_pos = rho.clamp(min=1e-6)
    nsr = (1.0 - rho_pos * rho_pos) / (rho_pos * rho_pos)

    a_base = C64 / A64.clamp(min=1e-30)
    a_corr = g64 * a_base
    k_ratio = torch.sqrt(B64 / A64.clamp(min=1e-30))

    return {
        "R_centered": R_centered,
        "R_dc": R_dc,
        "R_total": R_total,
        "rho": rho,
        "nsr": nsr,
        "a_base": a_base,
        "a_corr": a_corr,
        "k_ratio": k_ratio,
    }
