"""Custom Triton GPU kernels for Blackwell/CUDA with exact PyTorch fallbacks."""

from fin_jepa.kernels.triton_ops import (
    fused_entropic_ot_dual,
    fused_real_diagonal_ssm_scan,
    is_triton_available,
)

__all__ = [
    "fused_entropic_ot_dual",
    "fused_real_diagonal_ssm_scan",
    "is_triton_available",
]
