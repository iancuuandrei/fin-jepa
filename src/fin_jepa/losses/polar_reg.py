"""PolarReg (arXiv:2611.31216) plus SIGReg & RDMReg baselines for ablation contrast A1."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import torch
from scipy import stats
from torch import Tensor, nn


@lru_cache(maxsize=64)
def _chi_quantiles_np(batch_size: int, dim: int) -> np.ndarray:
    probs = (np.arange(1, batch_size + 1, dtype=np.float64) - 0.5) / float(batch_size)
    return np.asarray(stats.chi.ppf(probs, df=dim), dtype=np.float32)


@lru_cache(maxsize=64)
def _sphere_cosine_quantiles_np(num_pairs: int, dim: int) -> np.ndarray:
    """Exact quantiles of <u, v> for independent uniform vectors on S^{dim-1}.

    For dim >= 2, (1 + <u, v>) / 2 ~ Beta((dim - 1) / 2, (dim - 1) / 2).
    """
    probs = (np.arange(1, num_pairs + 1, dtype=np.float64) - 0.5) / float(num_pairs)
    alpha = 0.5 * max(dim - 1, 1)
    beta_q = stats.beta.ppf(probs, alpha, alpha)
    return np.asarray(2.0 * beta_q - 1.0, dtype=np.float32)


_DEVICE_QUANTILE_CACHE: dict[tuple[str, int, int, str], Tensor] = {}
_DEVICE_TRIU_CACHE: dict[tuple[int, str], tuple[Tensor, Tensor]] = {}


def _quantiles_tensor(kind: str, n: int, dim: int, device: torch.device) -> Tensor:
    key = (kind, n, dim, str(device))
    cached = _DEVICE_QUANTILE_CACHE.get(key)
    if cached is not None:
        return cached
    arr = _chi_quantiles_np(n, dim) if kind == "chi" else _sphere_cosine_quantiles_np(n, dim)
    t = torch.as_tensor(arr, device=device, dtype=torch.float32)
    if len(_DEVICE_QUANTILE_CACHE) > 64:
        _DEVICE_QUANTILE_CACHE.clear()
    _DEVICE_QUANTILE_CACHE[key] = t
    return t


def _triu_indices_cached(n: int, device: torch.device) -> tuple[Tensor, Tensor]:
    key = (n, str(device))
    cached = _DEVICE_TRIU_CACHE.get(key)
    if cached is not None:
        return cached
    ti, tj = torch.triu_indices(n, n, offset=1, device=device)
    if len(_DEVICE_TRIU_CACHE) > 32:
        _DEVICE_TRIU_CACHE.clear()
    _DEVICE_TRIU_CACHE[key] = (ti, tj)
    return ti, tj


if hasattr(torch, "compiler") and hasattr(torch.compiler, "disable"):
    _quantiles_tensor = torch.compiler.disable(_quantiles_tensor)  # type: ignore[assignment]
    _triu_indices_cached = torch.compiler.disable(_triu_indices_cached)  # type: ignore[assignment]


class PolarRegLoss(nn.Module):
    """Single-view PolarReg with detached targets (Das & Chaudhari, Eq. 10).

    Decomposes batch embeddings u_i = rho_i * u_hat_i and matches ONLY the
    separate radial (chi_d) and angular (uniform S^{d-1} pairwise inner-product)
    marginals without imposing independence. With one embedding per context,
    the view mean is the embedding itself. Unit step sizes give the radial
    quantile and the retracted Gauss-Newton direction. Set naive=True to
    reproduce the direct, dimension-scaled quantile loss used by v2.
    """

    def __init__(
        self,
        *,
        radial_weight: float = 1.0,
        angular_weight: float = 1.0,
        max_angular_samples: int | None = 2048,
        eps: float = 1e-6,
        naive: bool = False,
    ) -> None:
        super().__init__()
        self.radial_weight = float(radial_weight)
        self.angular_weight = float(angular_weight)
        self.max_angular_samples = (
            int(max_angular_samples) if max_angular_samples is not None else None
        )
        self.eps = float(eps)
        self.naive = naive

    def forward(self, embeddings: Tensor) -> dict[str, Tensor]:
        if embeddings.ndim != 2 or embeddings.shape[0] < 4 or embeddings.shape[1] < 2:
            raise ValueError("PolarReg requires [batch>=4, dim>=2] embeddings.")

        with torch.autocast(device_type=embeddings.device.type, enabled=False):
            u = embeddings.float()
            b, d = u.shape

            if not self.naive:
                return self._target_loss(u)

            # Radial marginal matching against chi_d quantiles (scaled by 1/sqrt(d))
            norms = torch.sqrt(u.square().sum(dim=-1) + self.eps)
            sorted_norms, _ = torch.sort(norms)
            chi_q = _quantiles_tensor("chi", b, d, u.device)
            radial_loss = torch.mean(((sorted_norms - chi_q) / math.sqrt(d)) ** 2)

            # Full-batch angular marginal matching on S^{d-1} (1024x1024 gram = 4 MB)
            u_hat = u / norms.unsqueeze(-1)
            if self.max_angular_samples is not None and b > self.max_angular_samples:
                idx = torch.linspace(0, b - 1, self.max_angular_samples, device=u.device).long()
                u_ang = u_hat[idx]
            else:
                u_ang = u_hat
            n_ang = u_ang.shape[0]
            gram = u_ang @ u_ang.T
            triu_i, triu_j = _triu_indices_cached(n_ang, u.device)
            cosines = gram[triu_i, triu_j].clamp(-1.0 + 1e-6, 1.0 - 1e-6)
            sorted_cos, _ = torch.sort(cosines)
            m = sorted_cos.numel()
            sphere_q = _quantiles_tensor("sphere", m, d, u.device)
            # Multiply by d so angular loss stays O(1) across embedding dimensions (Var(cos) = 1/d)
            angular_loss = float(d) * torch.mean((sorted_cos - sphere_q) ** 2)

            total = self.radial_weight * radial_loss + self.angular_weight * angular_loss
            return {
                "loss": total,
                "radial_loss": radial_loss.detach(),
                "angular_loss": angular_loss.detach(),
                "mean_norm": norms.mean().detach(),
                "std_norm": norms.std().detach(),
            }

    def _target_loss(self, z: Tensor) -> dict[str, Tensor]:
        with torch.no_grad():
            n, d = z.shape
            if self.max_angular_samples is not None and n > self.max_angular_samples:
                raise ValueError("Increase max_angular_samples to cover the full PolarReg batch")
            r = z.norm(dim=-1, keepdim=True)
            direction = z / r.clamp_min(self.eps)
            radii = _quantiles_tensor("chi", n, d, z.device)
            target_r = torch.empty_like(r).scatter_(0, r.argsort(dim=0), radii[:, None])
            i, j = _triu_indices_cached(n, z.device)
            dots = (direction @ direction.T)[i, j]
            quantiles = _quantiles_tensor("sphere", dots.numel(), d, z.device)
            gaps = torch.empty_like(dots).scatter_(0, dots.argsort(), quantiles) - dots
            # Symmetric pair errors, then project each row onto the sphere tangent.
            errors = z.new_zeros((n, n))
            errors[i, j] = gaps
            g = (errors + errors.T) @ direction
            g = g - (g * direction).sum(-1, keepdim=True) * direction
            jac = g @ direction.T
            c = jac[i, j] + jac[j, i]
            alpha = (c @ gaps) / (c @ c).clamp_min(1e-12)
            moved = direction + self.angular_weight * alpha * g
            moved = moved / moved.norm(dim=-1, keepdim=True).clamp_min(self.eps)
            target = torch.lerp(r, target_r, self.radial_weight) * moved
        return {
            "loss": (z - target).square().mean(),
            "radial_loss": (target_r - r).square().mean() / d,
            "angular_loss": gaps.square().mean() * d,
            "mean_norm": r.mean(),
            "std_norm": r.std(),
        }


class SIGRegLoss(nn.Module):
    """LeJEPA Epps-Pulley sliced isotropic Gaussian regularizer (Balestriero & LeCun, 2025)."""

    knots: Tensor

    def __init__(self, *, num_slices: int = 256, num_knots: int = 17, t_max: float = 5.0) -> None:
        super().__init__()
        self.num_slices = int(num_slices)
        self.register_buffer("knots", torch.linspace(-t_max, t_max, num_knots))

    def forward(self, embeddings: Tensor) -> dict[str, Tensor]:
        with torch.autocast(device_type=embeddings.device.type, enabled=False):
            u = embeddings.float()
            _, d = u.shape
            dirs = torch.randn((self.num_slices, d), device=u.device, dtype=torch.float32)
            dirs = dirs / dirs.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            proj = u @ dirs.T  # (B, S)
            t = self.knots.to(device=u.device, dtype=torch.float32).view(-1, 1, 1)  # (K, 1, 1)
            phase = t * proj.unsqueeze(0)  # (K, B, S)
            emp_cos = torch.cos(phase).mean(dim=1)  # (K, S)
            emp_sin = torch.sin(phase).mean(dim=1)  # (K, S)
            target_cf = torch.exp(-0.5 * self.knots.to(u.device).square()).unsqueeze(-1)
            weight = torch.exp(-0.5 * self.knots.to(u.device).square()).unsqueeze(-1)
            # LeJEPA Algorithm 1. Averaging over knots omits the batch size and
            # changes the scale by orders of magnitude for the 512/1024 batches.
            err = weight * ((emp_cos - target_cf).square() + emp_sin.square())
            loss = u.shape[0] * torch.trapezoid(err, self.knots.float(), dim=0).mean()
            return {"loss": loss}


class RDMRegLoss(nn.Module):
    """Rectified LpJEPA sliced-Wasserstein regularizer (ablation baseline A1 / A6)."""

    def __init__(self, *, num_slices: int = 256, zero_fraction: float = 0.75) -> None:
        super().__init__()
        self.num_slices = int(num_slices)
        self.mu = float(stats.norm.ppf(1.0 - zero_fraction))
        tail_prob = 1.0 - float(stats.norm.cdf(-self.mu))
        pdf = float(stats.norm.pdf(-self.mu))
        second_moment = (self.mu**2 + 1.0) * tail_prob + self.mu * pdf
        self.target_rms = math.sqrt(max(second_moment, 1e-8))

    def forward(self, embeddings: Tensor) -> dict[str, Tensor]:
        with torch.autocast(device_type=embeddings.device.type, enabled=False):
            u = embeddings.float()
            b, d = u.shape
            dirs = torch.randn((self.num_slices, d), device=u.device, dtype=torch.float32)
            dirs = dirs / dirs.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            target = (
                torch.clamp(torch.randn((b, d), device=u.device) + self.mu, min=0.0)
                / self.target_rms
            )
            p_u = torch.sort(u @ dirs.T, dim=0).values
            p_t = torch.sort(target @ dirs.T, dim=0).values
            loss = torch.mean((p_u - p_t).square())
            return {"loss": loss}
