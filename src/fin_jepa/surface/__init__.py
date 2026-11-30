"""Implied variance surface physics, no-arbitrage projections, Greeks, and Dealer GEX."""

from fin_jepa.surface.no_arbitrage import (
    ArbitrageDiagnostics,
    HardESSVISurfaceHead,
    HardSSVISurfaceHead,
    SurfaceGrid,
    bs_greeks,
    calendar_spread_slope,
    compute_dealer_gex,
    durrleman_butterfly_function,
    extract_causal_anchor_theta,
    static_arbitrage_diagnostics,
)

__all__ = [
    "ArbitrageDiagnostics",
    "HardESSVISurfaceHead",
    "HardSSVISurfaceHead",
    "SurfaceGrid",
    "bs_greeks",
    "calendar_spread_slope",
    "compute_dealer_gex",
    "durrleman_butterfly_function",
    "extract_causal_anchor_theta",
    "static_arbitrage_diagnostics",
]
