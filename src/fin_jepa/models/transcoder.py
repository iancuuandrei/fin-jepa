"""Post-hoc 16x overcomplete JumpReLU Temporal Sparse Transcoder (ablation A6).

Trained on frozen NAVL-AW-JEPA latents to map z_t -> z_{t+Delta} through a sparse
monosemantic dictionary, resolving sparse-fin-jepa's intrinsic-sparsity folding trade-off.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class _JumpReLUStep(torch.autograd.Function):
    """Exact JumpReLU forward with Straight-Through Estimator (STE) bandwidth gradient."""

    @staticmethod
    def forward(ctx: object, pre: Tensor, threshold: Tensor, bandwidth: float) -> Tensor:  # type: ignore[override]
        ctx.save_for_backward(pre, threshold)  # type: ignore[attr-defined]
        ctx.bandwidth = bandwidth  # type: ignore[attr-defined]
        return pre * (pre > threshold).to(pre.dtype)

    @staticmethod
    def backward(ctx: object, grad_out: Tensor) -> tuple[Tensor, Tensor, None]:  # type: ignore[override]
        pre, threshold = ctx.saved_tensors  # type: ignore[attr-defined]
        bw = float(ctx.bandwidth)  # type: ignore[attr-defined]
        active = (pre > threshold).to(grad_out.dtype)
        grad_pre = grad_out * active
        # Rectangular kernel STE around the discontinuity u = threshold
        in_band = ((pre - threshold).abs() < 0.5 * bw).to(grad_out.dtype)
        grad_thresh = -(threshold / bw) * in_band * grad_out
        return grad_pre, grad_thresh.sum(dim=0), None


class _L0Step(torch.autograd.Function):
    """Exact L0 indicator forward with smooth rectangular STE gradient for sparsity penalty."""

    @staticmethod
    def forward(ctx: object, pre: Tensor, threshold: Tensor, bandwidth: float) -> Tensor:  # type: ignore[override]
        ctx.save_for_backward(pre, threshold)  # type: ignore[attr-defined]
        ctx.bandwidth = bandwidth  # type: ignore[attr-defined]
        return (pre > threshold).to(pre.dtype)

    @staticmethod
    def backward(ctx: object, grad_out: Tensor) -> tuple[Tensor, Tensor, None]:  # type: ignore[override]
        pre, threshold = ctx.saved_tensors  # type: ignore[attr-defined]
        bw = float(ctx.bandwidth)  # type: ignore[attr-defined]
        in_band = ((pre - threshold).abs() < 0.5 * bw).to(grad_out.dtype) / bw
        return grad_out * in_band, -(grad_out * in_band).sum(dim=0), None


class JumpReLUTemporalTranscoder(nn.Module):
    """Overcomplete sparse transcoder approximating cross-time dynamics z_t -> z_{t+h}."""

    def __init__(
        self,
        d_lat: int,
        *,
        expansion: int = 16,
        init_threshold: float = 0.25,
        bandwidth: float = 0.1,
        l0_weight: float = 1e-3,
        emp_weight: float = 0.25,
    ) -> None:
        super().__init__()
        self.d_lat = d_lat
        self.d_dict = d_lat * expansion
        self.bandwidth = float(bandwidth)
        self.l0_weight = float(l0_weight)
        self.emp_weight = float(emp_weight)

        self.w_enc = nn.Linear(d_lat, self.d_dict)
        self.w_dec = nn.Linear(self.d_dict, d_lat)
        self.log_threshold = nn.Parameter(
            torch.full((self.d_dict,), float(torch.log(torch.tensor(init_threshold))))
        )

    @property
    def threshold(self) -> Tensor:
        return torch.exp(self.log_threshold).clamp(1e-3, 10.0)

    def encode_sparse(self, z_t: Tensor) -> tuple[Tensor, Tensor]:
        """Return sparse JumpReLU activations ``f(z_t)`` and exact L0 indicator mask."""
        pre = F.relu(self.w_enc(z_t))
        thresh = self.threshold.to(pre.dtype)
        acts = _JumpReLUStep.apply(pre, thresh, self.bandwidth)
        l0_mask = _L0Step.apply(pre, thresh, self.bandwidth)
        return acts, l0_mask

    def forward(
        self,
        z_t: Tensor,
        z_pred: Tensor,
        z_emp: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Reconstruct predicted next latent ``z_pred`` through sparse transition circuits."""
        acts, l0_mask = self.encode_sparse(z_t)
        # Unit-norm decoder columns prevent scale cheating on thresholds
        w_norm = F.normalize(self.w_dec.weight, dim=0)
        z_hat = F.linear(acts, w_norm, self.w_dec.bias)

        pred_mse = (z_hat - z_pred.detach()).square().mean()
        emp_mse = (
            (z_hat - z_emp.detach()).square().mean() if z_emp is not None else z_t.new_zeros(())
        )
        l0_per_sample = l0_mask.sum(dim=-1).mean()
        loss = pred_mse + self.emp_weight * emp_mse + self.l0_weight * l0_per_sample
        return {
            "loss": loss,
            "pred_mse": pred_mse.detach(),
            "emp_mse": emp_mse.detach(),
            "active_features": l0_per_sample.detach(),
            "sparsity_fraction": (1.0 - l0_per_sample / float(self.d_dict)).detach(),
            "z_hat": z_hat,
            "sparse_acts": acts,
        }
