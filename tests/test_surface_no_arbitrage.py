"""Mathematical verification of SSVI/Durrleman static no-arbitrage, Greeks, and Dealer GEX."""

from __future__ import annotations

import torch

from fin_jepa.surface.no_arbitrage import (
    HardSSVISurfaceHead,
    SurfaceGrid,
    bs_greeks,
    compute_dealer_gex,
    static_arbitrage_diagnostics,
)


def test_hard_ssvi_head_has_zero_static_arbitrage_even_on_extreme_latents() -> None:
    torch.manual_seed(42)
    grid = SurfaceGrid()
    head = HardSSVISurfaceHead(in_dim=32, grid=grid)

    # Stress-test with extreme +/- 5-sigma latents
    z_extreme = 5.0 * torch.randn(64, 32)
    w, params = head(z_extreme)

    assert w.shape == (64, grid.n_k, grid.n_tau)
    assert torch.isfinite(w).all()
    assert bool((w > 0).all())
    # Verify Gatheral-Jacquier parameter invariants
    assert bool((params["eta"] * (1.0 + params["rho"].abs()) <= 2.0).all())
    assert bool((torch.diff(params["theta"], dim=-1) >= 0.0).all())

    diag = static_arbitrage_diagnostics(w, grid.k_tensor(), grid.tau_tensor())
    assert diag.calendar_violation_rate == 0.0
    assert diag.butterfly_violation_rate == 0.0
    assert diag.min_calendar_slope >= -1e-6
    assert diag.min_durrleman_g >= -1e-6
    assert diag.dupire_local_variance_min >= -1e-6


def test_bs_greeks_put_call_parity_and_finite_differences() -> None:
    spot = torch.tensor([100.0, 105.0, 95.0], dtype=torch.float64)
    strike = torch.tensor([100.0, 100.0, 100.0], dtype=torch.float64)
    tau = torch.tensor([0.25, 0.5, 0.1], dtype=torch.float64)
    iv = torch.tensor([0.22, 0.30, 0.45], dtype=torch.float64)
    rate = 0.03

    calls = bs_greeks(spot, strike, tau, iv, is_call=torch.ones(3, dtype=torch.bool), rate=rate)
    puts = bs_greeks(spot, strike, tau, iv, is_call=torch.zeros(3, dtype=torch.bool), rate=rate)

    # Put-call parity: C - P = S - K * exp(-r * tau)
    rhs = spot - strike * torch.exp(torch.as_tensor(-rate, dtype=torch.float64) * tau)
    assert torch.allclose(calls["price"] - puts["price"], rhs, atol=1e-8)

    # Numerical delta & gamma verification in FP64 (avoids FP32 second-difference cancellation)
    eps = 1e-3
    c_up = bs_greeks(spot + eps, strike, tau, iv, rate=rate)["price"]
    c_dn = bs_greeks(spot - eps, strike, tau, iv, rate=rate)["price"]
    fd_delta = (c_up - c_dn) / (2.0 * eps)
    fd_gamma = (c_up - 2.0 * calls["price"] + c_dn) / (eps * eps)
    assert torch.allclose(calls["delta"], fd_delta, atol=1e-6)
    assert torch.allclose(calls["gamma"], fd_gamma, atol=1e-5)


def test_dealer_gex_sign_flips_cleanly() -> None:
    spot = torch.full((4,), 500.0)
    gamma = torch.full((4,), 0.02)
    long_gex = compute_dealer_gex(spot, gamma, torch.tensor([100.0, 50.0, 25.0, 10.0]))
    short_gex = compute_dealer_gex(spot, gamma, torch.tensor([-100.0, -50.0, -25.0, -10.0]))
    assert float(long_gex.item()) > 0.0
    assert float(short_gex.item()) < 0.0
    assert torch.isclose(long_gex, -short_gex)
