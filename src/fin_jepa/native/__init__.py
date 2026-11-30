"""High-throughput C++20/OpenMP native kernels with transparent NumPy fallback."""

from fin_jepa.native.accel import (
    BootstrapResult,
    accumulate_opra_chunk_fast,
    aggregate_bbo_subbars_chunk_fast,
    bin_surface_and_gex_fast,
    bs_implied_vol_fast,
    causal_ema_stats_fast,
    causal_subbar_ffill_fast,
    finalize_surface_accum_fast,
    is_native_available,
    moving_block_bootstrap_fast,
    scattering_logsig_fast,
)

__all__ = [
    "BootstrapResult",
    "accumulate_opra_chunk_fast",
    "aggregate_bbo_subbars_chunk_fast",
    "bin_surface_and_gex_fast",
    "bs_implied_vol_fast",
    "causal_ema_stats_fast",
    "causal_subbar_ffill_fast",
    "finalize_surface_accum_fast",
    "is_native_available",
    "moving_block_bootstrap_fast",
    "scattering_logsig_fast",
]
