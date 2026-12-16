"""Structurally constrained multimodal encoders for NAVL-AW-JEPA.

Implements:
1. SurfaceWNOEncoder: 2D Wavelet-Fourier Neural Operator (WNO/FNO) over masked
   (log-moneyness k, tenor tau) implied variance surfaces.
2. WaveletScatteringLogSig: Multi-scale Haar scattering + depth-2 truncated
   Log-Signature (increments + antisymmetric Levy areas) front-end.
3. MicrostructureSSMEncoder: Real-diagonal selective SSM over Kyle-Obizhaeva
   normalized microstructure streams (satisfying Feng et al.'s constrained-mixing law).
"""

from __future__ import annotations

import math
from functools import lru_cache

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from fin_jepa.kernels.triton_ops import fused_real_diagonal_ssm_scan

# (frames per spatial pass, frames to retain without checkpointing,
#  fold Haar in NHWC, use fixed-grid dense DFT).
# Keep the reference implementation as a timed control and fallback.
SURFACE_PLANS = {
    "reference": (1024, 0, False, False),
    "reuse_2048": (2048, 4096, False, False),
    "fft_1024": (1024, 2048, True, False),
    "dft_1024": (1024, 2048, True, True),
    "dft_2048": (2048, 2048, True, True),
    "dft_4096": (4096, 0, True, True),
    # Unchunked, zero-recompute plans for high-VRAM GPUs (RTX PRO 6000 96 GB / H100 80 GB).
    "full_fft": (8192, 8192, False, False),
    "full_fft_nhwc": (8192, 8192, True, False),
    "full_dft": (8192, 8192, True, True),
    "full_dft_autotune": (8192, 8192, True, True),
}


def surface_compile_mode(plan: str) -> str:
    """Return the torch.compile mode paired with a surface execution plan."""
    if plan not in SURFACE_PLANS:
        raise ValueError(f"Unknown surface plan: {plan}")
    return "max-autotune-no-cudagraphs" if plan == "full_dft_autotune" else "default"


@lru_cache(maxsize=16)
def _fourier_bases(h: int, w: int, mk: int, mt: int) -> tuple[Tensor, Tensor]:
    """Orthonormal analysis/synthesis for just the modes retained by the WNO."""
    pixels = torch.eye(h * w, dtype=torch.float64, device="cpu").reshape(-1, h, w)
    modes = torch.fft.rfft2(pixels, norm="ortho")
    kept = torch.cat((modes[:, :mk, :mt], modes[:, -mk:, :mt]), dim=1)
    # irfft mirrors interior columns. DC and the even-width Nyquist column
    # occur only once. The two rows for each mode multiply its real/imag pair.
    scale = torch.full((mt,), 2.0, device="cpu")
    scale[0] = 1.0
    if w % 2 == 0 and mt == w // 2 + 1:
        scale[-1] = 1.0
    analysis = torch.view_as_real(kept).flatten(1).T.contiguous().float()
    synthesis = torch.view_as_real(kept * scale).flatten(1).float()
    return analysis, synthesis


def _spectral_fft_mix(
    xr: Tensor,
    w_pos_re: Tensor,
    w_pos_im: Tensor,
    w_neg_re: Tensor,
    w_neg_im: Tensor,
    modes_k: int,
    modes_tau: int,
) -> Tensor:
    """Eager cuFFT complex spectral mixing (avoids TorchInductor ComplexFloat stride bugs)."""
    with torch.autocast(device_type=xr.device.type, enabled=False):
        xf = xr.float().contiguous()
        _, _, h, w = xf.shape
        x_ft = torch.fft.rfft2(xf, norm="ortho")
        out_ft = torch.zeros_like(x_ft)

        mk = min(modes_k, h // 2)
        mt = min(modes_tau, w // 2 + 1)

        w_pos = torch.complex(w_pos_re[:, :, :mk, :mt].float(), w_pos_im[:, :, :mk, :mt].float())
        w_neg = torch.complex(w_neg_re[:, :, :mk, :mt].float(), w_neg_im[:, :, :mk, :mt].float())
        out_ft[:, :, :mk, :mt] = torch.einsum("bixy,ioxy->boxy", x_ft[:, :, :mk, :mt], w_pos)
        out_ft[:, :, -mk:, :mt] = torch.einsum("bixy,ioxy->boxy", x_ft[:, :, -mk:, :mt], w_neg)

        out: Tensor = torch.fft.irfft2(out_ft, s=(h, w), norm="ortho")
        return out


if hasattr(torch, "compiler") and hasattr(torch.compiler, "disable"):
    _spectral_fft_mix = torch.compiler.disable(_spectral_fft_mix)  # type: ignore[assignment]


class SpectralConv2d(nn.Module):
    """Factorized 2D Fourier Neural Operator spectral convolution over (k, tau) modes."""

    analysis: Tensor | None
    synthesis: Tensor | None

    def __init__(
        self,
        channels: int,
        modes_k: int = 5,
        modes_tau: int = 4,
        *,
        rank_divisor: int = 2,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.rank = max(16, channels // rank_divisor)
        self.modes_k = modes_k
        self.modes_tau = modes_tau
        self.register_buffer("analysis", None, persistent=False)
        self.register_buffer("synthesis", None, persistent=False)
        self.down = nn.Conv2d(channels, self.rank, kernel_size=1)
        self.up = nn.Conv2d(self.rank, channels, kernel_size=1)
        scale = 1.0 / math.sqrt(self.rank * self.rank)
        # Separate real/imag weights keep full BF16/torch.compile/safetensors compatibility
        self.w_pos_re = nn.Parameter(scale * torch.randn(self.rank, self.rank, modes_k, modes_tau))
        self.w_pos_im = nn.Parameter(scale * torch.randn(self.rank, self.rank, modes_k, modes_tau))
        self.w_neg_re = nn.Parameter(scale * torch.randn(self.rank, self.rank, modes_k, modes_tau))
        self.w_neg_im = nn.Parameter(scale * torch.randn(self.rank, self.rank, modes_k, modes_tau))

    def _mix_retained(self, x: Tensor, analysis: Tensor, synthesis: Tensor) -> Tensor:
        # Replace many tiny full-grid FFTs and zero-filled spectra by two
        # projections and a real block representation of the complex products.
        n, c, h, w = x.shape
        mk, mt = min(self.modes_k, h // 2), min(self.modes_tau, w // 2 + 1)
        with torch.autocast(device_type=x.device.type, enabled=False):
            re = torch.cat((self.w_pos_re[:, :, :mk, :mt], self.w_neg_re[:, :, :mk, :mt]), 2)
            im = torch.cat((self.w_pos_im[:, :, :mk, :mt], self.w_neg_im[:, :, :mk, :mt]), 2)
            rows = torch.cat((torch.cat((re, im), 1), torch.cat((-im, re), 1)), 0)
            weights = rows.permute(2, 3, 0, 1).flatten(0, 1).float().contiguous()
            # permute(0, 2, 3, 1) is zero-copy when x is channels_last (NHWC).
            spatial = x.permute(0, 2, 3, 1).reshape(n, h * w, c).float()
            modes = (analysis @ spatial).reshape(n, -1, 2 * c)
            mixed = torch.bmm(modes.transpose(0, 1), weights)
            pixels = synthesis @ mixed.transpose(0, 1).reshape(n, -1, c)
            return pixels.reshape(n, h, w, c).permute(0, 3, 1, 2)

    def forward(self, x: Tensor) -> Tensor:
        """Apply 2D spectral convolution to ``(N, C, H, W)`` in FP32 for FFT stability."""
        orig_dtype = x.dtype
        xr = self.down(x)
        if self.analysis is not None and self.synthesis is not None:
            y: Tensor = self.up(
                self._mix_retained(xr, self.analysis, self.synthesis).to(orig_dtype)
            )
            return y
        out = _spectral_fft_mix(
            xr,
            self.w_pos_re,
            self.w_pos_im,
            self.w_neg_re,
            self.w_neg_im,
            self.modes_k,
            self.modes_tau,
        )
        projected: Tensor = self.up(out.to(orig_dtype))
        return projected


class HaarWaveletBlock2d(nn.Module):
    """2D multi-scale Haar wavelet detail branch capturing sharp ATM/0DTE kinks."""

    folded = False

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.detail_proj = nn.Sequential(
            nn.Conv2d(4 * channels, channels, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=1),
        )

    def forward(self, x: Tensor) -> Tensor:
        _, _, h, w = x.shape
        # Pad if odd dimensions
        pad_h = h % 2
        pad_w = w % 2
        xp = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate") if (pad_h or pad_w) else x
        if self.folded:
            # Compose the 4 Haar signs with the learned 1x1 projection. The
            # resulting stride-2 kernel avoids materializing four feature maps.
            proj = self.detail_proj[0]
            assert isinstance(proj, nn.Conv2d)
            ll, lh, hl, hh = proj.weight.flatten(1).chunk(4, dim=1)
            kernel = 0.5 * torch.stack(
                (
                    ll + lh + hl + hh,
                    ll - lh + hl - hh,
                    ll + lh - hl - hh,
                    ll - lh - hl + hh,
                ),
                dim=-1,
            ).unflatten(-1, (2, 2))
            mixed = F.conv2d(xp, kernel, proj.bias, stride=2)
            mixed = self.detail_proj[2](self.detail_proj[1](mixed))
            return F.interpolate(mixed, size=(h, w), mode="bilinear", align_corners=False)
        x00 = xp[:, :, 0::2, 0::2]
        x01 = xp[:, :, 0::2, 1::2]
        x10 = xp[:, :, 1::2, 0::2]
        x11 = xp[:, :, 1::2, 1::2]

        ll = 0.5 * (x00 + x01 + x10 + x11)
        lh = 0.5 * (x00 - x01 + x10 - x11)
        hl = 0.5 * (x00 + x01 - x10 - x11)
        hh = 0.5 * (x00 - x01 - x10 + x11)
        coeffs = torch.cat((ll, lh, hl, hh), dim=1)
        mixed = self.detail_proj(coeffs)
        up = F.interpolate(mixed, size=(h, w), mode="bilinear", align_corners=False)
        return up


class WNO2dLayer(nn.Module):
    """Hybrid 2D Wavelet + Fourier Neural Operator layer with residual gating."""

    def __init__(
        self,
        channels: int,
        *,
        modes_k: int = 5,
        modes_tau: int = 4,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.spectral = SpectralConv2d(channels, modes_k=modes_k, modes_tau=modes_tau)
        self.wavelet = HaarWaveletBlock2d(channels)
        self.pointwise = nn.Conv2d(channels, channels, kernel_size=1)
        self.norm1 = nn.GroupNorm(num_groups=min(8, channels), num_channels=channels)
        self.ffn = nn.Sequential(
            nn.Conv2d(channels, 2 * channels, kernel_size=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv2d(2 * channels, channels, kernel_size=1),
        )
        self.norm2 = nn.GroupNorm(num_groups=min(8, channels), num_channels=channels)

    def forward(self, x: Tensor) -> Tensor:
        h = self.spectral(x) + self.wavelet(x) + self.pointwise(x)
        x = self.norm1(x + F.gelu(h))
        out: Tensor = self.norm2(x + self.ffn(x))
        return out


class SurfaceWNOEncoder(nn.Module):
    """2D Wavelet-Fourier Operator Encoder for masked implied variance surfaces.

    Input:
        surface: ``(B, T, C_surf, N_k, N_tau)``
        mask: optional ``(B, T, N_k, N_tau)`` visibility mask (1 = observed, 0 = masked)
    Output:
        ``(B, T, d_model)`` per-step surface embeddings.
    """

    coords: Tensor
    # One 1024-window context contains 8192 independent 16x12 surfaces. Bound
    # the spatial activations before temporal fusion and full-batch losses.
    max_frames_per_chunk = 1024
    retain_frames = 0
    channels_last = False

    def __init__(
        self,
        in_channels: int,
        d_model: int,
        *,
        n_layers: int = 4,
        n_k: int = 16,
        n_tau: int = 12,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.d_model = d_model
        self.n_k = n_k
        self.n_tau = n_tau

        # Coordinate grid (k, tau) appended as 2 spatial channels for operator geometry awareness
        k_coord = torch.linspace(-1.0, 1.0, n_k).view(1, 1, n_k, 1).expand(1, 1, n_k, n_tau)
        tau_coord = torch.linspace(-1.0, 1.0, n_tau).view(1, 1, 1, n_tau).expand(1, 1, n_k, n_tau)
        self.register_buffer("coords", torch.cat((k_coord, tau_coord), dim=1))
        self.mask_token = nn.Parameter(torch.zeros(1, in_channels, 1, 1))

        self.lift = nn.Conv2d(in_channels + 3, d_model, kernel_size=1)
        self.layers = nn.ModuleList([WNO2dLayer(d_model, dropout=dropout) for _ in range(n_layers)])
        # Spatial pooling: weighted attention pooling + global mean/max concatenation -> d_model
        self.pool_attn = nn.Conv2d(d_model, 1, kernel_size=1)
        self.out_proj = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

    def forward(self, surface: Tensor, mask: Tensor | None = None) -> Tensor:
        b, t, c, hk, wt = surface.shape
        x = surface.reshape(b * t, c, hk, wt)
        vis = None if mask is None else mask.reshape(b * t, 1, hk, wt)
        n = b * t
        needs_chunking = n > self.max_frames_per_chunk
        needs_ckpt = torch.is_grad_enabled() and n > self.retain_frames
        out: Tensor
        if needs_chunking or needs_ckpt:
            out = self._encode_chunks(x, vis)
        else:
            out = self._encode_frames(x, vis)
        return out.reshape(b, t, self.d_model)

    @torch.compiler.disable
    def _encode_chunks(self, x: Tensor, vis: Tensor | None) -> Tensor:
        # Keep checkpoint replay outside Dynamo, including the eager FFT. Do
        # not reuse autocast weights across independently replayed graphs.
        device = x.device.type
        parts: list[Tensor] = []
        with torch.autocast(
            device_type=device,
            enabled=torch.is_autocast_enabled(device),
            dtype=torch.get_autocast_dtype(device),
            cache_enabled=False,
        ):
            chunk = self.max_frames_per_chunk
            for start in range(0, x.size(0), chunk):
                sl = slice(start, start + chunk)
                mask = None if vis is None else vis[sl]
                # Retain the LAST chunks so backward frees them before replay.
                if torch.is_grad_enabled() and x.size(0) - start > self.retain_frames:
                    # Preserve dropout on replay, even when inputs have no gradients.
                    parts.append(
                        checkpoint(
                            self._encode_frames,
                            x[sl],
                            mask,
                            use_reentrant=False,
                            preserve_rng_state=True,
                        )
                    )
                else:
                    parts.append(self._encode_frames(x[sl], mask))
        return torch.cat(parts, dim=0)

    def _encode_frames(self, x: Tensor, mask: Tensor | None) -> Tensor:
        n, _, hk, wt = x.shape
        if mask is None:
            vis = torch.ones((n, 1, hk, wt), device=x.device, dtype=x.dtype)
        else:
            vis = mask.to(x.dtype)
            x = x * vis + self.mask_token.to(x.dtype) * (1.0 - vis)

        coords = self.coords.to(device=x.device, dtype=x.dtype).expand(n, -1, -1, -1)
        lifted = torch.cat((x, vis, coords), dim=1)
        if self.channels_last:
            lifted = lifted.contiguous(memory_format=torch.channels_last)
        h = self.lift(lifted)
        for layer in self.layers:
            h = layer(h)

        # Constrained spatial readout (attention-weighted + global average)
        attn_logits = self.pool_attn(h).flatten(2)  # (BT, 1, K*Tau)
        attn_weights = torch.softmax(attn_logits, dim=-1)
        pooled_attn = torch.bmm(attn_weights, h.flatten(2).transpose(1, 2)).squeeze(1)
        pooled_mean = h.mean(dim=(-2, -1))
        out: Tensor = self.out_proj(torch.cat((pooled_attn, pooled_mean), dim=-1))
        return out


def configure_surfaces(model: nn.Module, plan: str) -> None:
    """Apply one measured plan to online, target and supervised WNO encoders."""
    chunk, retain, folded, dense = SURFACE_PLANS[plan]
    for encoder in model.modules():
        if not isinstance(encoder, SurfaceWNOEncoder):
            continue
        encoder.max_frames_per_chunk = chunk
        encoder.retain_frames = retain
        encoder.channels_last = folded
        encoder.to(memory_format=torch.channels_last if folded else torch.contiguous_format)
        for layer in encoder.layers:
            assert isinstance(layer, WNO2dLayer)
            layer.wavelet.folded = encoder.channels_last
            spec = layer.spectral
            spec.analysis = spec.synthesis = None
            if dense:
                h, w = encoder.n_k, encoder.n_tau
                mk = min(spec.modes_k, h // 2)
                mt = min(spec.modes_tau, w // 2 + 1)
                a, s = _fourier_bases(h, w, mk, mt)
                spec.analysis = a.to(device=encoder.coords.device)
                spec.synthesis = s.to(device=encoder.coords.device)


class WaveletScatteringLogSig(nn.Module):
    """Parameter-free multi-scale Haar scattering + depth-2 Log-Signature front-end.

    Extracts:
    - Order-1 & Order-2 dyadic wavelet modulus averages (multi-scale volatility & roughness);
    - Cross-scale return-volatility leverage covariance (Morel-Mallat-Bouchaud);
    - Depth-1 path increments & Depth-2 antisymmetric Levy areas (monotone time-warp invariant).
    """

    triu_i: Tensor
    triu_j: Tensor

    def __init__(self, in_channels: int, *, num_scales: int = 3) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_scales = num_scales
        n_pairs = (in_channels * (in_channels - 1)) // 2
        # Features: S1, S2, leverage, mean, std, depth-1 increments, and depth-2 Levy areas
        self.out_dim = (2 * num_scales + max(num_scales - 1, 0) + 3) * in_channels + n_pairs
        triu_i, triu_j = torch.triu_indices(in_channels, in_channels, offset=1)
        self.register_buffer("triu_i", triu_i, persistent=False)
        self.register_buffer("triu_j", triu_j, persistent=False)

    def forward(self, sub_seq: Tensor) -> Tensor:
        """Transform ``(..., L, C)`` into ``(..., out_dim)`` rough-path/scattering features."""
        orig_shape = sub_seq.shape[:-2]
        l_steps, c = sub_seq.shape[-2], sub_seq.shape[-1]
        x = sub_seq.reshape(-1, l_steps, c).float()

        # Depth-1 increment & Depth-2 antisymmetric Levy areas A_ab = 0.5 * sum(X_a dX_b - X_b dX_a)
        x_rel = x - x[:, :1, :]
        dx = torch.diff(x, dim=1)  # (N, L-1, C)
        inc = x_rel[:, -1, :]  # (N, C)
        x_mid = 0.5 * (x_rel[:, :-1, :] + x_rel[:, 1:, :])
        # Single batched GEMM + antisymmetrization: (N, C, C)
        prod = torch.bmm(x_mid.transpose(1, 2), dx)
        area_mat = 0.5 * (prod - prod.transpose(1, 2))
        if c == self.in_channels:
            ti, tj = self.triu_i, self.triu_j
        else:
            ti, tj = torch.triu_indices(c, c, offset=1, device=x.device)
        levy_raw = area_mat[:, ti, tj]
        levy_areas = torch.sign(levy_raw) * torch.log1p(levy_raw.abs())

        # Multi-scale dyadic Haar scattering + cross-scale return-volatility leverage
        s1_list: list[Tensor] = []
        s2_list: list[Tensor] = []
        lev_list: list[Tensor] = []
        cur = x.transpose(1, 2)  # (N, C, L)
        prev_mod: Tensor | None = None
        for _ in range(self.num_scales):
            if cur.shape[-1] < 2:
                pad_zero = torch.zeros((x.shape[0], c), device=x.device, dtype=torch.float32)
                s1_list.append(pad_zero)
                lev_list.append(pad_zero)
                if prev_mod is not None:
                    s2_list.append(pad_zero)
                continue
            even = cur[:, :, 0 : 2 * (cur.shape[-1] // 2) : 2]
            odd = cur[:, :, 1 : 2 * (cur.shape[-1] // 2) : 2]
            approx = 0.5 * (even + odd)
            detail = 0.5 * (odd - even)
            mod = detail.abs()
            s1_list.append(mod.mean(dim=-1))
            # Return-volatility leverage proxy: covariance between signed detail and next modulus
            if detail.shape[-1] > 1:
                lev = (detail[:, :, :-1] * mod[:, :, 1:]).mean(dim=-1)
            else:
                lev = torch.zeros((x.shape[0], c), device=x.device, dtype=torch.float32)
            lev_list.append(lev)
            if prev_mod is not None:
                # Order-2 scattering: high-frequency fluctuation of lower-scale modulus
                pm_even = prev_mod[:, :, 0 : 2 * (prev_mod.shape[-1] // 2) : 2]
                pm_odd = prev_mod[:, :, 1 : 2 * (prev_mod.shape[-1] // 2) : 2]
                s2_list.append((0.5 * (pm_odd - pm_even)).abs().mean(dim=-1))
            prev_mod = mod
            cur = approx

        mean_feat = x.mean(dim=1)
        std_feat = x.std(dim=1, unbiased=False)
        parts = [*s1_list, *s2_list, *lev_list, mean_feat, std_feat, inc, levy_areas]
        out = torch.cat(parts, dim=-1)
        return out.reshape(*orig_shape, self.out_dim).to(sub_seq.dtype)


class RealDiagonalSSMBlock(nn.Module):
    """Selective real-diagonal continuous-time SSM block (non-oscillatory, O(T) causal scan)."""

    def __init__(self, d_model: int, *, d_state: int = 32, dropout: float = 0.05) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.norm1 = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, 2 * d_model)
        # Input-dependent decay rate delta_t(x) > 0 and input/output projections
        self.dt_proj = nn.Linear(d_model, d_model)
        self.log_a = nn.Parameter(torch.linspace(-3.0, 0.5, d_model))
        self.b_proj = nn.Linear(d_model, d_model)
        self.c_proj = nn.Linear(d_model, d_model)
        self.d_skip = nn.Parameter(torch.ones(d_model))
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Causal selective real-diagonal scan over ``(B, T, d_model)``."""
        b, t, d = x.shape
        u_norm = self.norm1(x)
        u, gate = self.in_proj(u_norm).chunk(2, dim=-1)
        # Strictly negative real poles: decay in (0, 1) -> guaranteed non-oscillatory stability
        a_pos = F.softplus(self.log_a).view(1, 1, d)
        dt = F.softplus(self.dt_proj(u_norm)) * 0.25
        decay = torch.exp(-dt * a_pos)  # (B, T, D)
        drive = dt * self.b_proj(u)  # (B, T, D)
        c_gate = self.c_proj(u_norm)

        h_seq = fused_real_diagonal_ssm_scan(decay, drive)
        y = c_gate * h_seq + self.d_skip * u
        y = self.out_proj(y * F.silu(gate))
        x = x + self.drop(y)
        out: Tensor = x + self.ffn(self.norm2(x))
        return out


class MicrostructureSSMEncoder(nn.Module):
    """Encodes underlying liquidity & flow streams via Scattering/LogSig + Real-Diagonal SSM.

    Input: ``(B, T, L_sub, C_micro)`` Kyle-Obizhaeva normalized sub-interval observations.
    Output: ``(B, T, d_model)`` per-step microstructure state embeddings.
    """

    def __init__(
        self,
        in_channels: int,
        d_model: int,
        *,
        n_layers: int = 4,
        scattering_scales: int = 3,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.scattering = WaveletScatteringLogSig(in_channels, num_scales=scattering_scales)
        self.input_proj = nn.Sequential(
            nn.Linear(self.scattering.out_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            [RealDiagonalSSMBlock(d_model, dropout=dropout) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, micro: Tensor) -> Tensor:
        feats = self.scattering(micro)  # (B, T, out_dim)
        h: Tensor = self.input_proj(feats)
        for block in self.blocks:
            h = block(h)
        out: Tensor = self.final_norm(h)
        return out
