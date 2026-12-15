"""Arbitrage-free implied variance surface geometry, SSVI projection, Greeks, and Dealer GEX."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

DEFAULT_TAU_DAYS: tuple[float, ...] = (
    1.0,
    2.0,
    4.0,
    7.0,
    14.0,
    21.0,
    30.0,
    45.0,
    60.0,
    90.0,
    120.0,
    180.0,
)


@dataclass(frozen=True, slots=True)
class SurfaceGrid:
    """Canonical (log-moneyness k, maturity tau in years) surface grid."""

    n_k: int = 16
    n_tau: int = 12
    k_min: float = -0.35
    k_max: float = 0.25
    tau_days: tuple[float, ...] = DEFAULT_TAU_DAYS

    def __post_init__(self) -> None:
        if self.n_k < 4:
            raise ValueError(
                "SurfaceGrid requires n_k >= 4 for finite-difference Durrleman checks."
            )
        if len(self.tau_days) != self.n_tau or self.n_tau < 2:
            raise ValueError("tau_days length must equal n_tau >= 2.")
        if any(b <= a for a, b in zip(self.tau_days, self.tau_days[1:], strict=False)):
            raise ValueError("tau_days must be strictly increasing.")
        if not (
            math.isfinite(self.k_min) and math.isfinite(self.k_max) and self.k_min < self.k_max
        ):
            raise ValueError("SurfaceGrid needs increasing finite strike bounds")
        if not all(math.isfinite(x) for x in self.tau_days) or self.tau_days[0] <= 0.0:
            raise ValueError("tau_days must be strictly positive.")

    def binning(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Nearest-node cell boundaries, with the original finite observation support."""
        k = np.linspace(self.k_min, self.k_max, self.n_k)
        tau = np.asarray(self.tau_days, dtype=np.float64) / 365.0
        return (
            np.r_[self.k_min, (k[:-1] + k[1:]) / 2, np.nextafter(self.k_max, np.inf)],
            np.r_[0.0, (tau[:-1] + tau[1:]) / 2, tau[-1] * 1.5],
            tau,
        )

    def k_tensor(
        self,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> Tensor:
        return torch.linspace(self.k_min, self.k_max, self.n_k, device=device, dtype=dtype)

    def tau_tensor(
        self, *, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32
    ) -> Tensor:
        return torch.tensor(self.tau_days, device=device, dtype=dtype) / 365.0


@dataclass(frozen=True, slots=True)
class ArbitrageDiagnostics:
    """Numerical static no-arbitrage audit over a batch of total variance surfaces."""

    calendar_violation_rate: float
    butterfly_violation_rate: float
    min_calendar_slope: float
    min_durrleman_g: float
    dupire_local_variance_min: float


def calendar_spread_slope(w: Tensor, tau_grid: Tensor) -> Tensor:
    """Compute forward finite-difference calendar slope dw/dtau along the last axis.

    Args:
        w: Total implied variance tensor of shape ``(..., N_k, N_tau)``.
        tau_grid: Strictly increasing maturities in years of shape ``(N_tau,)``.
    """
    dtau = torch.diff(tau_grid).clamp_min(1e-8)
    return torch.diff(w, dim=-1) / dtau


def durrleman_butterfly_function(w: Tensor, k_grid: Tensor) -> Tensor:
    """Evaluate Durrleman's butterfly convexity density factor g(k, tau) >= 0.

    Uses second-order central finite differences on interior log-moneyness nodes
    (shape ``(..., N_k - 2, N_tau)``).
    """
    if w.shape[-2] != len(k_grid):
        raise ValueError(f"Expected w.shape[-2] == {len(k_grid)}, got {w.shape[-2]}.")
    dk = (k_grid[1] - k_grid[0]).clamp_min(1e-8)
    w_mid = w[..., 1:-1, :].clamp_min(1e-8)
    w_k = (w[..., 2:, :] - w[..., :-2, :]) / (2.0 * dk)
    w_kk = (w[..., 2:, :] - 2.0 * w[..., 1:-1, :] + w[..., :-2, :]) / (dk * dk)
    k_mid = k_grid[1:-1].view(*([1] * (w.ndim - 2)), -1, 1)
    term1 = (1.0 - (k_mid * w_k) / (2.0 * w_mid)) ** 2
    term2 = (w_k**2 / 4.0) * (1.0 / w_mid + 0.25)
    return term1 - term2 + 0.5 * w_kk


def static_arbitrage_diagnostics(
    w: Tensor,
    k_grid: Tensor,
    tau_grid: Tensor,
    *,
    tol: float = -1e-6,
) -> ArbitrageDiagnostics:
    """Audit calendar monotonicity, Durrleman butterfly convexity, and Dupire local variance."""
    with torch.no_grad():
        w_f = w.float()
        k_f = k_grid.to(device=w_f.device, dtype=torch.float32)
        tau_f = tau_grid.to(device=w_f.device, dtype=torch.float32)
        dw_dtau = calendar_spread_slope(w_f, tau_f)
        g_val = durrleman_butterfly_function(w_f, k_f)
        cal_viol = float((dw_dtau < tol).float().mean().item())
        bfly_viol = float((g_val < tol).float().mean().item())
        # Evaluate Dupire local variance on overlapping interior grid (N_k-2, N_tau-1)
        g_overlap = g_val[..., :-1].clamp_min(1e-6)
        local_var = dw_dtau[..., 1:-1, :] / g_overlap
        return ArbitrageDiagnostics(
            calendar_violation_rate=cal_viol,
            butterfly_violation_rate=bfly_viol,
            min_calendar_slope=float(dw_dtau.min().item()),
            min_durrleman_g=float(g_val.min().item()),
            dupire_local_variance_min=float(local_var.min().item()),
        )


class HardSSVISurfaceHead(nn.Module):
    """Differentiable hard-projected SSVI decoder with 0.00% static arbitrage by construction.

    Implements Gatheral & Jacquier (2014) Example 4.2:
        phi(theta) = eta / (theta^gamma * (1 + theta)^(1 - gamma))
    with hard parameter constraints:
        theta(tau_1) > 0, theta(tau_{j+1}) >= theta(tau_j)  (cumulative softplus)
        rho in (-0.95, 0.95)
        gamma in (0.02, 0.50)
        eta in (0, 1.96 / (1 + |rho|)]
    which mathematically guarantee both Theorem 4.1 (calendar) and Theorem 4.2 (butterfly)
    for all theta > 0 and all k in R.
    """

    k_grid: Tensor
    tau_grid: Tensor

    def __init__(
        self,
        in_dim: int,
        grid: SurfaceGrid | None = None,
        *,
        hidden_dim: int = 128,
        safety_margin: float = 1.96,
    ) -> None:
        super().__init__()
        self.grid = grid or SurfaceGrid()
        self.safety_margin = float(safety_margin)
        self.register_buffer("k_grid", self.grid.k_tensor())
        self.register_buffer("tau_grid", self.grid.tau_tensor())
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, self.grid.n_tau + 3),
        )

    def decode_params(self, z: Tensor) -> dict[str, Tensor]:
        """Map latent representation ``(..., in_dim)`` to strictly valid SSVI parameters."""
        raw = self.net(z)
        theta_raw = raw[..., : self.grid.n_tau]
        rho_raw = raw[..., self.grid.n_tau]
        gamma_raw = raw[..., self.grid.n_tau + 1]
        eta_raw = raw[..., self.grid.n_tau + 2]

        # Strictly positive, strictly non-decreasing ATM total variance curve theta(tau)
        increments = F.softplus(theta_raw - 3.0) + 1e-4
        theta = torch.cumsum(increments, dim=-1)

        rho = 0.95 * torch.tanh(rho_raw)
        gamma = 0.02 + 0.48 * torch.sigmoid(gamma_raw)
        eta_max = self.safety_margin / (1.0 + rho.abs())
        eta = eta_max * torch.sigmoid(eta_raw)
        return {"theta": theta, "rho": rho, "gamma": gamma, "eta": eta}

    def forward(self, z: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        """Decode latent ``(..., in_dim)`` into arbitrage-free variance ``(..., N_k, N_tau)``.

        Always executes in FP32 even under BF16 autocast so Durrleman convexity and
        ``log(w)`` gradients remain numerically exact.
        """
        with torch.autocast(device_type=z.device.type, enabled=False):
            zf = z.float()
            params = self.decode_params(zf)
            theta = params["theta"].unsqueeze(-2)  # (..., 1, N_tau)
            rho = params["rho"].unsqueeze(-1).unsqueeze(-1)  # (..., 1, 1)
            gamma = params["gamma"].unsqueeze(-1).unsqueeze(-1)
            eta = params["eta"].unsqueeze(-1).unsqueeze(-1)

            phi = eta / (theta.pow(gamma) * (1.0 + theta).pow(1.0 - gamma))
            k = self.k_grid.to(device=zf.device, dtype=torch.float32).view(
                *([1] * (zf.ndim - 1)), -1, 1
            )
            phi_k = phi * k
            radicand = (phi_k + rho).square() + (1.0 - rho.square()).clamp_min(1e-6)
            w = 0.5 * theta * (1.0 + rho * phi_k + torch.sqrt(radicand))
            return w.clamp_min(1e-7), params


def _interpolate_unseen_tenors_iv2(
    w_curve: Tensor,
    any_seen: Tensor,
    tau: Tensor,
    *,
    fallback_iv: float = 0.25,
) -> Tensor:
    """Fill unobserved tenors by linearly interpolating ``iv^2 = w / tau`` across observed tenors.

    Strictly operates per-sample using ONLY tenors observed inside that sample's causal context
    (zero cross-sample leakage, zero hardcoded high-vol Crypto bias on low-vol US equities).
    Falls back to ``fallback_iv**2`` ONLY if all ``N_tau`` tenors in a sample are unobserved.
    """
    b, n_tau = w_curve.shape
    device = w_curve.device
    tau_vec = tau.to(device=device, dtype=torch.float32)
    iv2 = (w_curve / tau_vec.view(1, n_tau).clamp_min(1e-8)).clamp(1e-4, 25.0)

    left_v = torch.zeros_like(iv2)
    left_t = torch.zeros_like(iv2)
    has_l = torch.zeros((b, n_tau), device=device, dtype=torch.bool)
    run_v = torch.zeros((b,), device=device, dtype=torch.float32)
    run_t = torch.zeros((b,), device=device, dtype=torch.float32)
    run_ok = torch.zeros((b,), device=device, dtype=torch.bool)
    for j in range(n_tau):
        m = any_seen[:, j]
        run_v = torch.where(m, iv2[:, j], run_v)
        run_t = torch.where(m, tau_vec[j].expand(b), run_t)
        run_ok = run_ok | m
        left_v[:, j] = run_v
        left_t[:, j] = run_t
        has_l[:, j] = run_ok

    right_v = torch.zeros_like(iv2)
    right_t = torch.zeros_like(iv2)
    has_r = torch.zeros((b, n_tau), device=device, dtype=torch.bool)
    run_v = torch.zeros((b,), device=device, dtype=torch.float32)
    run_t = torch.zeros((b,), device=device, dtype=torch.float32)
    run_ok = torch.zeros((b,), device=device, dtype=torch.bool)
    for j in range(n_tau - 1, -1, -1):
        m = any_seen[:, j]
        run_v = torch.where(m, iv2[:, j], run_v)
        run_t = torch.where(m, tau_vec[j].expand(b), run_t)
        run_ok = run_ok | m
        right_v[:, j] = run_v
        right_t[:, j] = run_t
        has_r[:, j] = run_ok

    tau_exp = tau_vec.view(1, n_tau).expand(b, n_tau)
    denom = (right_t - left_t).clamp_min(1e-8)
    alpha = ((tau_exp - left_t) / denom).clamp(0.0, 1.0)
    lin = left_v + alpha * (right_v - left_v)

    both = has_l & has_r
    only_l = has_l & (~has_r)
    only_r = (~has_l) & has_r
    fb = torch.full_like(iv2, float(fallback_iv) ** 2)
    filled_iv2 = torch.where(both, lin, fb)
    filled_iv2 = torch.where(only_l, left_v, filled_iv2)
    filled_iv2 = torch.where(only_r, right_v, filled_iv2)
    final_iv2 = torch.where(any_seen, iv2, filled_iv2)
    return (final_iv2 * tau_exp).clamp(1e-6, 20.0)


def extract_causal_anchor_theta(
    context_surface: Tensor,
    surface_mask: Tensor | None,
    grid: SurfaceGrid,
) -> Tensor:
    """Extract strictly-causal masked carry-forward ATM variance curve ``(B, N_tau)``.

    Uses ONLY visible cells ``(surface_mask > 0.5) & (w > 1e-6)`` over ``context_surface``
    (zero future leakage, zero mask leakage on hidden cells). Unseen strikes fall back to the
    nearest observed strike within the same tenor, and unseen tenors interpolate ``iv^2 = w/tau``
    across observed tenors of the same sample (asset-scale-invariant across 12% SPY and 70% BTC).
    """
    with torch.no_grad():
        w_seq = context_surface[:, :, 0].float()  # (B, T_ctx, N_k, N_tau)
        obs = (w_seq > 1e-6) if surface_mask is None else (surface_mask > 0.5) & (w_seq > 1e-6)
        b, t_ctx, n_k, n_tau = w_seq.shape
        device = w_seq.device
        tau = grid.tau_tensor(device=device, dtype=torch.float32)
        k_vec = grid.k_tensor(device=device, dtype=torch.float32)

        cur_w = torch.zeros((b, n_k, n_tau), device=device, dtype=torch.float32)
        seen = torch.zeros((b, n_k, n_tau), device=device, dtype=torch.bool)
        for ti in range(t_ctx):
            m = obs[:, ti]
            cur_w = torch.where(m, w_seq[:, ti], cur_w)
            seen = seen | m

        # Prefer ATM strike; if ATM was unseen across T_ctx, use nearest observed strike by |k|
        k_dist = k_vec.abs().view(1, n_k, 1).expand(b, n_k, n_tau)
        big = torch.full_like(k_dist, 1e6)
        masked_dist = torch.where(seen, k_dist, big)
        best_k = torch.argmin(masked_dist, dim=1, keepdim=True)  # (B, 1, N_tau)
        nearest_w = torch.gather(cur_w, dim=1, index=best_k).squeeze(1)  # (B, N_tau)
        any_seen = seen.any(dim=1)  # (B, N_tau)

        # Interpolate unseen tenors in iv^2 = w / tau from observed tenors (no 55% Crypto smear!)
        theta_raw = _interpolate_unseen_tenors_iv2(nearest_w, any_seen, tau, fallback_iv=0.25)
        # Enforce strictly positive non-decreasing ATM curve
        mono, _ = torch.cummax(theta_raw.clamp(1e-6, 20.0), dim=-1)
        ramp = torch.arange(n_tau, device=device, dtype=torch.float32) * 1e-6
        return mono + ramp


class HardESSVISurfaceHead(nn.Module):
    """Arbitrage-free per-tenor Extended SSVI (eSSVI) decoder with exact (u, v) box-cone.

    Implements Corbetta, Cohort, Laachir & Martini (2019) / Hendriks & Martini (2019) eSSVI
    in wing-slope coordinates ``u_j = psi_j * (1 + rho_j)`` and ``v_j = psi_j * (1 - rho_j)``:
        theta_j > 0, theta_j strictly increasing across tenors j = 0..N_tau-1
        cap_j = min(2 * safety_margin, safety_margin * sqrt(theta_j))  (non-decreasing)
        u_0, v_0 in (0.02 * cap_0, 0.98 * cap_0)
        u_j in [u_{j-1}, min(cap_j, (theta_j / theta_{j-1}) * u_{j-1})]
        v_j in [v_{j-1}, min(cap_j, (theta_j / theta_{j-1}) * v_{j-1})]
    Let M=max(u,v)=psi*(1+abs(rho)). The cap gives M<4 and
    psi*M <= M^2 < 4*theta, sufficient for the SSVI butterfly bounds.
    Linear interpolation of (theta,u,v) preserves the concave cap and
    0 <= x' <= x*theta'/theta for each wing x, by the endpoint ratios.

    For fixed forward log-moneyness k, y=k/(2w) satisfies
    theta/w = (1-u*y)*(1+v*y), with both factors positive. Implicit
    differentiation of the quadratic in evaluate_slices gives w' the sign
    of theta'/w + u'*y*(1+v*y) - v'*y*(1-u*y). For y>=0 the lower
    bound is (theta'/theta)*(1-u*y), and for y<0 exchange u and v
    and negate y. Thus w is nondecreasing across the interpolated range.
    Grid finite differences are a separate numerical diagnostic.
    """

    k_grid: Tensor
    tau_grid: Tensor

    def __init__(
        self,
        in_dim: int,
        grid: SurfaceGrid | None = None,
        *,
        hidden_dim: int = 192,
        safety_margin: float = 1.96,
    ) -> None:
        super().__init__()
        self.grid = grid or SurfaceGrid()
        if not 0.0 < safety_margin < 2.0:
            raise ValueError("eSSVI safety_margin must be between 0 and 2, exclusively")
        self.safety_margin = float(safety_margin)
        self.register_buffer("k_grid", self.grid.k_tensor())
        self.register_buffer("tau_grid", self.grid.tau_tensor())
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 3 * self.grid.n_tau),
        )
        # Zero-init final linear layer so residual ATM anchor starts near exact carry-forward!
        final_linear = self.net[-1]
        if isinstance(final_linear, nn.Linear):
            nn.init.zeros_(final_linear.weight)
            nn.init.zeros_(final_linear.bias)

    def decode_params(self, z: Tensor, *, anchor_theta: Tensor | None = None) -> dict[str, Tensor]:
        """Map ``(..., in_dim)`` to strictly arbitrage-free per-tenor ``(theta, psi, rho)``."""
        raw = self.net(z)
        n_tau = self.grid.n_tau
        theta_raw = raw[..., :n_tau]
        u_raw = raw[..., n_tau : 2 * n_tau]
        v_raw = raw[..., 2 * n_tau :]

        if anchor_theta is not None:
            base = anchor_theta.to(device=z.device, dtype=torch.float32).clamp(1e-6, 20.0)
            while base.ndim < theta_raw.ndim:
                base = base.unsqueeze(-2)
            base = base.expand_as(theta_raw)
            mono_base, _ = torch.cummax(base, dim=-1)
            base_inc_0 = mono_base[..., :1]
            base_inc_rest = (mono_base[..., 1:] - mono_base[..., :-1]).clamp_min(1e-6)
            base_inc = torch.cat((base_inc_0, base_inc_rest), dim=-1)
            mult = torch.exp(1.5 * torch.tanh(theta_raw))
            increments = (base_inc * mult).clamp_min(1e-6)
        else:
            increments = F.softplus(theta_raw - 5.0) + 1e-5

        theta = torch.cumsum(increments, dim=-1)
        # Separate adjacent ATM levels even after float32 rounding.
        rel_ramp = 1.0 + 1e-3 * torch.arange(n_tau, device=z.device, dtype=torch.float32)
        theta = theta * rel_ramp
        cap = torch.minimum(
            torch.full_like(theta, 2.0 * self.safety_margin),
            self.safety_margin * torch.sqrt(theta),
        )

        u_prev = (0.02 + 0.96 * torch.sigmoid(u_raw[..., 0])) * cap[..., 0]
        v_prev = (0.02 + 0.96 * torch.sigmoid(v_raw[..., 0])) * cap[..., 0]
        u_list = [u_prev]
        v_list = [v_prev]
        for j in range(1, n_tau):
            ratio = theta[..., j] / theta[..., j - 1].clamp_min(1e-8)
            u_hi = torch.minimum(cap[..., j], u_prev * ratio)
            v_hi = torch.minimum(cap[..., j], v_prev * ratio)
            u_j = u_prev + torch.sigmoid(u_raw[..., j]) * (u_hi - u_prev).clamp_min(0.0)
            v_j = v_prev + torch.sigmoid(v_raw[..., j]) * (v_hi - v_prev).clamp_min(0.0)
            u_list.append(u_j)
            v_list.append(v_j)
            u_prev = u_j
            v_prev = v_j

        u = torch.stack(u_list, dim=-1)
        v = torch.stack(v_list, dim=-1)
        return self._wing_params(theta, u, v)

    @staticmethod
    def _wing_params(theta: Tensor, u: Tensor, v: Tensor) -> dict[str, Tensor]:
        # A separate clamp on rho would change the implied wings.
        return {"theta": theta, "psi": 0.5 * (u + v), "rho": (u - v) / (u + v), "u": u, "v": v}

    def interpolate_params(self, params: dict[str, Tensor], tau: Tensor) -> dict[str, Tensor]:
        """Interpolate (theta, u, v) linearly between tenor nodes, without extrapolation."""
        nodes = self.tau_grid.to(params["theta"])
        query = tau.to(nodes)
        if query.ndim != 1 or not bool(((query >= nodes[0]) & (query <= nodes[-1])).all()):
            raise ValueError("Expected a vector of maturities within the tenor grid")
        hi = torch.searchsorted(nodes, query.contiguous()).clamp(1, nodes.numel() - 1)
        lo = hi - 1
        f = (query - nodes[lo]) / (nodes[hi] - nodes[lo])

        def interp(x: Tensor) -> Tensor:
            return torch.lerp(x[..., lo], x[..., hi], f)

        return self._wing_params(interp(params["theta"]), interp(params["u"]), interp(params["v"]))

    @staticmethod
    def evaluate_slices(params: dict[str, Tensor], k_grid: Tensor) -> Tensor:
        """Positive root of w^2 - (theta + (u-v)k/2)w - uv k^2/4 = 0."""
        theta = params["theta"].unsqueeze(-2)
        u = params["u"].unsqueeze(-2)
        v = params["v"].unsqueeze(-2)
        k = k_grid.to(theta).view(-1, 1)
        a = theta + 0.5 * (u - v) * k
        b = u * v * k.square()
        root = torch.sqrt(a.square() + b)
        # Rationalize the negative branch to avoid subtractive cancellation.
        denom = torch.where(a < 0, root - a, torch.ones_like(a))
        return 0.5 * torch.where(a < 0, b / denom, a + root)

    def forward(
        self, z: Tensor, *, anchor_theta: Tensor | None = None
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Decode latent states to eSSVI slices on the configured grid."""
        with torch.autocast(device_type=z.device.type, enabled=False):
            params = self.decode_params(z.float(), anchor_theta=anchor_theta)
            return self.evaluate_slices(params, self.k_grid), params


def _norm_cdf(x: Tensor) -> Tensor:
    return 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


def _norm_pdf(x: Tensor) -> Tensor:
    return torch.exp(-0.5 * x.square()) / math.sqrt(2.0 * math.pi)


def bs_greeks(
    spot: Tensor,
    strike: Tensor,
    tau: Tensor,
    iv: Tensor,
    *,
    is_call: Tensor | None = None,
    rate: float = 0.0,
) -> dict[str, Tensor]:
    """Compute exact Black-Scholes price, delta, gamma, and vega (per unit vol)."""
    s = spot.clamp_min(1e-8)
    k = strike.clamp_min(1e-8)
    t = tau.clamp_min(1e-6)
    vol = iv.clamp_min(1e-5)
    sqrt_t = torch.sqrt(t)
    vol_sqrt_t = vol * sqrt_t
    d1 = (torch.log(s / k) + (rate + 0.5 * vol.square()) * t) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t

    pdf_d1 = _norm_pdf(d1)
    cdf_d1 = _norm_cdf(d1)
    cdf_d2 = _norm_cdf(d2)
    disc = torch.exp(torch.as_tensor(-rate, device=s.device, dtype=s.dtype) * t)

    call_price = s * cdf_d1 - k * disc * cdf_d2
    put_price = call_price - s + k * disc
    call_delta = cdf_d1
    put_delta = cdf_d1 - 1.0

    if is_call is None:
        price = call_price
        delta = call_delta
    else:
        mask = is_call.bool()
        price = torch.where(mask, call_price, put_price)
        delta = torch.where(mask, call_delta, put_delta)

    gamma = pdf_d1 / (s * vol_sqrt_t)
    vega = s * pdf_d1 * sqrt_t
    return {"price": price, "delta": delta, "gamma": gamma, "vega": vega}


def compute_dealer_gex(
    spot: Tensor,
    gamma: Tensor,
    signed_open_interest: Tensor,
    *,
    contract_multiplier: float = 100.0,
) -> Tensor:
    """Compute dollar Dealer Gamma Exposure per 1% spot move summed across active contracts.

    Positive GEX indicates dealers are net long gamma (liquidity-supplying / stabilizing);
    negative GEX indicates dealers are net short gamma (pro-cyclical / liquidity-draining).
    """
    return torch.sum(
        signed_open_interest * gamma * contract_multiplier * spot.square() * 0.01,
        dim=-1,
    )
