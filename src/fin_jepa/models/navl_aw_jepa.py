"""Full NAVL-AW-JEPA multimodal model with scaling presets (0.5M / 2M / 8M / 24M) & ablations."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from fin_jepa.losses.adapted_sinkhorn import LatentAdaptedWassersteinLoss, sinkhorn_divergence
from fin_jepa.losses.ou_likelihood import CoupledOUMixtureLoss, coupled_ou_conditional_cov
from fin_jepa.losses.polar_reg import PolarRegLoss, RDMRegLoss, SIGRegLoss
from fin_jepa.models.encoders import MicrostructureSSMEncoder, SurfaceWNOEncoder
from fin_jepa.models.predictor import LaplaceLiftMoEPredictor
from fin_jepa.surface.no_arbitrage import (
    HardESSVISurfaceHead,
    HardSSVISurfaceHead,
    SurfaceGrid,
    extract_causal_anchor_theta,
)


@dataclass(frozen=True, slots=True)
class ModelConfig:
    """Complete architectural & ablation configuration for NAVL-AW-JEPA."""

    name: str = "base_8m"
    d_model: int = 224
    d_lat: int = 64
    wno_layers: int = 4
    ssm_layers: int = 4
    n_experts: int = 4
    top_k: int = 2
    n_poles: int = 16
    predictor_hidden: int = 384
    surface_channels: int = 4
    micro_channels: int = 8
    scattering_scales: int = 3
    n_k: int = 16
    n_tau: int = 12
    horizons: tuple[float, ...] = (1.0, 4.0, 15.0, 60.0)
    dropout: float = 0.05
    regularizer: str = "polar_reg"  # polar_reg | polar_reg_32 | sig_reg | rdm_reg | none
    transition_loss: str = "aw2"  # ou_gmm | ou_fixed_cov | aw2 | w2 | mse
    modality_mode: str = "multimodal"  # multimodal | surface_only | micro_only
    use_ema_target: bool = True
    ema_decay: float = 0.996
    polar_weight: float = 0.5
    aw2_weight: float = 1.0
    surface_recon_weight: float = 0.25
    aux_liquidity_weight: float = 0.25
    balance_weight: float = 0.01
    # v2 upgrades (default to v1 values for 100% backwards compatibility with v1 checkpoints)
    surface_head_type: str = "ssvi"  # ssvi (v1 global 3-param) | essvi (v2 per-tenor 0% arb)
    use_har_context: bool = False  # True = inject 12-dim 5m/1h/1d/1w causal HAR + residual skip
    use_surface_anchor: bool = False  # True = modulate causal carry-forward ATM anchor in eSSVI


MODEL_PRESETS: dict[str, ModelConfig] = {
    "tiny": ModelConfig(
        name="tiny",
        d_model=64,
        d_lat=32,
        wno_layers=2,
        ssm_layers=2,
        n_experts=2,
        top_k=2,
        predictor_hidden=128,
    ),
    "small_2m": ModelConfig(
        name="small_2m",
        d_model=128,
        d_lat=48,
        wno_layers=3,
        ssm_layers=3,
        n_experts=4,
        top_k=2,
        predictor_hidden=224,
    ),
    "base_8m": ModelConfig(
        name="base_8m",
        d_model=224,
        d_lat=64,
        wno_layers=4,
        ssm_layers=4,
        n_experts=4,
        top_k=2,
        predictor_hidden=384,
    ),
    "large_24m": ModelConfig(
        name="large_24m",
        d_model=352,
        d_lat=64,
        wno_layers=6,
        ssm_layers=6,
        n_experts=8,
        top_k=2,
        predictor_hidden=512,
    ),
}


class MultimodalEncoder(nn.Module):
    """Joint Surface WNO + Microstructure SSM encoder with gated fusion into d_lat."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.surface_encoder = SurfaceWNOEncoder(
            in_channels=config.surface_channels,
            d_model=config.d_model,
            n_layers=config.wno_layers,
            n_k=config.n_k,
            n_tau=config.n_tau,
            dropout=config.dropout,
        )
        self.micro_encoder = MicrostructureSSMEncoder(
            in_channels=config.micro_channels,
            d_model=config.d_model,
            n_layers=config.ssm_layers,
            scattering_scales=config.scattering_scales,
            dropout=config.dropout,
        )
        # Gated cross-modal fusion (preserves modality ablation modes cleanly)
        self.fusion_gate = nn.Sequential(
            nn.Linear(2 * config.d_model, config.d_model),
            nn.LayerNorm(config.d_model),
            nn.Sigmoid(),
        )
        self.fusion_proj = nn.Sequential(
            nn.Linear(2 * config.d_model, config.d_model),
            nn.LayerNorm(config.d_model),
            nn.GELU(),
        )
        self.temporal_pool = nn.GRU(
            input_size=config.d_model,
            hidden_size=config.d_model,
            num_layers=1,
            batch_first=True,
        )
        self.bottleneck = nn.Sequential(
            nn.Linear(config.d_model, config.d_model),
            nn.GELU(),
            nn.Linear(config.d_model, config.d_lat),
        )

    def encode_sequence(
        self,
        surface: Tensor,
        micro: Tensor,
        surface_mask: Tensor | None = None,
    ) -> Tensor:
        """Encode sequence ``(B, T, ...)`` into per-step latent trajectory ``(B, T, d_lat)``."""
        mode = self.config.modality_mode
        if mode == "surface_only":
            s_emb = self.surface_encoder(surface, mask=surface_mask)
            m_emb = torch.zeros_like(s_emb)
        elif mode == "micro_only":
            m_emb = self.micro_encoder(micro)
            s_emb = torch.zeros_like(m_emb)
        else:
            s_emb = self.surface_encoder(surface, mask=surface_mask)
            m_emb = self.micro_encoder(micro)

        concat = torch.cat((s_emb, m_emb), dim=-1)
        gate = self.fusion_gate(concat)
        fused = gate * s_emb + (1.0 - gate) * m_emb + self.fusion_proj(concat)
        gru_out, _ = self.temporal_pool(fused)
        out: Tensor = self.bottleneck(fused + gru_out)
        return out

    def forward(
        self,
        surface: Tensor,
        micro: Tensor,
        surface_mask: Tensor | None = None,
    ) -> Tensor:
        """Return the current fused context state ``z_t`` of shape ``(B, d_lat)``."""
        seq_z = self.encode_sequence(surface, micro, surface_mask=surface_mask)
        return seq_z[:, -1, :]


class NAVLAWJEPA(nn.Module):
    """No-Arbitrage Vol-Liquidity Adapted-Wasserstein JEPA World Model."""

    horizons: Tensor

    def __init__(self, config: ModelConfig | None = None, grid: SurfaceGrid | None = None) -> None:
        super().__init__()
        self.config = config or MODEL_PRESETS["base_8m"]
        self.grid = grid or SurfaceGrid(n_k=self.config.n_k, n_tau=self.config.n_tau)
        self.register_buffer("horizons", torch.tensor(self.config.horizons, dtype=torch.float32))

        self.online_encoder = MultimodalEncoder(self.config)
        self.target_encoder: MultimodalEncoder | None = None
        if self.config.use_ema_target:
            self.target_encoder = copy.deepcopy(self.online_encoder).eval()
            for param in self.target_encoder.parameters():
                param.requires_grad_(False)

        self.predictor = LaplaceLiftMoEPredictor(
            d_lat=self.config.d_lat,
            d_hidden=self.config.predictor_hidden,
            n_poles=self.config.n_poles,
            n_experts=self.config.n_experts,
            top_k=self.config.top_k,
        )
        self.surface_head: HardSSVISurfaceHead | HardESSVISurfaceHead
        if self.config.surface_head_type == "essvi":
            self.surface_head = HardESSVISurfaceHead(
                in_dim=self.config.d_lat,
                grid=self.grid,
                hidden_dim=max(192, self.config.d_model),
            )
        elif self.config.surface_head_type == "ssvi":
            self.surface_head = HardSSVISurfaceHead(
                in_dim=self.config.d_lat,
                grid=self.grid,
                hidden_dim=max(128, self.config.d_model // 2),
            )
        else:
            raise ValueError(f"Unknown surface_head_type: {self.config.surface_head_type!r}")
        # Auxiliary readout predicting future underlying (log_rv_ratio, log_spread_ratio)
        self.liquidity_head = nn.Sequential(
            nn.Linear(self.config.d_lat, max(64, self.config.d_lat)),
            nn.GELU(),
            nn.Linear(max(64, self.config.d_lat), 2),
        )
        # Optional v2 multi-scale 7-day causal HAR context conditioning & direct linear skip
        self.har_norm: nn.LayerNorm | None = None
        self.har_ctx_proj: nn.Sequential | None = None
        self.har_liq_skip: nn.Linear | None = None
        if self.config.use_har_context:
            self.har_norm = nn.LayerNorm(12)
            har_last = nn.Linear(max(64, self.config.d_lat), self.config.d_lat)
            nn.init.zeros_(har_last.weight)
            nn.init.zeros_(har_last.bias)
            self.har_ctx_proj = nn.Sequential(
                nn.Linear(12, max(64, self.config.d_lat)),
                nn.GELU(),
                har_last,
            )
            self.har_liq_skip = nn.Linear(12, len(self.config.horizons) * 2)
            nn.init.zeros_(self.har_liq_skip.weight)
            nn.init.zeros_(self.har_liq_skip.bias)

        self.reg_loss = self._build_regularizer(self.config.regularizer)
        self.aw2_loss = LatentAdaptedWassersteinLoss()
        self.ou_gmm_loss = CoupledOUMixtureLoss()
        # Register frozen temporal covariance buffers ONLY for ou_fixed_cov so legacy/ou_gmm
        # state_dicts remain 100% key-identical with completed v3 checkpoints.
        if self.config.transition_loss == "ou_fixed_cov":
            eye_h = torch.eye(len(self.config.horizons), dtype=torch.float32)
            self.register_buffer("fixed_ou_cov_h", eye_h.clone())
            self.register_buffer("fixed_ou_chol_h", eye_h.clone())

    @staticmethod
    def _build_regularizer(name: str) -> nn.Module | None:
        if name == "polar_reg":
            return PolarRegLoss()
        if name == "polar_reg_32":
            return PolarRegLoss(naive=False, radial_weight=3.0, angular_weight=2.0)
        if name == "polar_radial":
            return PolarRegLoss(naive=False, radial_weight=1.0, angular_weight=0.0)
        if name == "polar_angular":
            return PolarRegLoss(naive=False, radial_weight=0.0, angular_weight=1.0)
        if name == "polar_naive":
            return PolarRegLoss(naive=True)
        if name == "sig_reg":
            return SIGRegLoss()
        if name == "rdm_reg":
            return RDMRegLoss()
        if name == "none":
            return None
        raise ValueError(f"Unknown regularizer: {name!r}")

    @torch.no_grad()
    def calibrate_fixed_ou_covariance(
        self,
        batches: list[dict[str, Tensor]],
        *,
        use_bf16: bool = False,
    ) -> dict[str, Any]:
        """Freeze a single router-weighted step-0 OU temporal covariance across training batches."""
        if self.config.transition_loss != "ou_fixed_cov":
            raise RuntimeError(
                "calibrate_fixed_ou_covariance requires transition_loss='ou_fixed_cov'"
            )
        if not batches:
            raise ValueError("At least one calibration batch is required.")
        was_training = self.training
        self.eval()
        n_h = len(self.config.horizons)
        device = self.horizons.device
        accum = torch.zeros((n_h, n_h), device=device, dtype=torch.float32)
        total_n = 0
        try:
            for batch in batches:
                with torch.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
                ):
                    z_ctx = self.online_encoder(
                        batch["context_surface"],
                        batch["context_micro"],
                        surface_mask=batch["surface_mask"],
                    )
                    har_in = self._prepare_har_context(
                        batch.get("context_har"), batch_size=z_ctx.shape[0], device=device
                    )
                    z_pred_in = z_ctx
                    if (
                        har_in is not None
                        and self.har_norm is not None
                        and self.har_ctx_proj is not None
                    ):
                        z_pred_in = z_ctx + self.har_ctx_proj(self.har_norm(har_in).to(z_ctx.dtype))
                    pred = self.predictor(z_pred_in, self.horizons)
                cov = coupled_ou_conditional_cov(
                    pred["expert_poles"],
                    pred["expert_weights"],
                    self.horizons,
                    jitter=self.ou_gmm_loss.jitter,
                )  # (B, E, H, H)
                gates = pred["router_gates"].float()  # (B, E)
                accum = accum + (cov * gates[..., None, None]).sum(dim=(0, 1))
                total_n += int(z_ctx.shape[0])
            cov_mean = 0.5 * (accum / max(total_n, 1) + (accum / max(total_n, 1)).T)
            chol = torch.linalg.cholesky(cov_mean)
            cov_buf = self.get_buffer("fixed_ou_cov_h")
            chol_buf = self.get_buffer("fixed_ou_chol_h")
            cov_buf.copy_(cov_mean)
            chol_buf.copy_(chol)
            eigs = torch.linalg.eigvalsh(cov_mean)
            logdet_h = float((2.0 * torch.log(torch.diagonal(chol).clamp_min(1e-8))).mean().item())
            stats = {
                "num_batches": len(batches),
                "num_samples": total_n,
                "eig_min": float(eigs[0].item()),
                "eig_max": float(eigs[-1].item()),
                "logdet_h": logdet_h,
            }
        finally:
            if was_training:
                self.train()
        return stats

    @torch.no_grad()
    def scale_last_layer(self, scale: float) -> None:
        """Multiply ONLY the final bottleneck projection and sync EMA target."""
        if not (scale > 0.0):
            raise ValueError(f"scale must be strictly positive, got {scale}")
        last = self.online_encoder.bottleneck[-1]
        if not isinstance(last, nn.Linear):
            raise TypeError(f"Expected Linear final bottleneck layer, got {type(last).__name__}")
        last.weight.mul_(float(scale))
        if last.bias is not None:
            last.bias.mul_(float(scale))
        if self.target_encoder is not None:
            self.target_encoder.load_state_dict(self.online_encoder.state_dict())

    @torch.no_grad()
    def calibrate_last_layer_norm(
        self,
        context_surface: Tensor,
        context_micro: Tensor,
        *,
        target_norm: float,
        surface_mask: Tensor | None = None,
        use_bf16: bool = False,
    ) -> dict[str, float]:
        """Scale ONLY the final bottleneck layer so E[||z_ctx||_2] == target_norm at step 0.

        Preserves exact centered direction geometry and leaves all upstream WNO/SSM/GELU
        layers untouched, then copies online weights into the EMA target encoder.
        """
        if not (target_norm > 0.0):
            raise ValueError(f"target_norm must be strictly positive, got {target_norm}")
        was_training = self.online_encoder.training
        self.online_encoder.eval()
        try:
            with torch.autocast(
                device_type=context_surface.device.type, dtype=torch.bfloat16, enabled=use_bf16
            ):
                z0 = self.online_encoder(context_surface, context_micro, surface_mask=surface_mask)
            pre_norm = float(z0.float().norm(dim=-1).mean().item())
            if pre_norm <= 1e-12:
                raise RuntimeError("Initial latent norm is zero; cannot calibrate last layer.")
            scale = float(target_norm) / pre_norm
            self.scale_last_layer(scale)
            with torch.autocast(
                device_type=context_surface.device.type, dtype=torch.bfloat16, enabled=use_bf16
            ):
                z1 = self.online_encoder(context_surface, context_micro, surface_mask=surface_mask)
            post_norm = float(z1.float().norm(dim=-1).mean().item())
        finally:
            if was_training:
                self.online_encoder.train()
        return {"pre_norm": pre_norm, "scale_factor": scale, "post_norm": post_norm}

    @torch.no_grad()
    def calibrate_last_layer_norm_batches(
        self,
        batches: list[dict[str, Tensor]],
        *,
        target_norm: float,
        use_bf16: bool = False,
    ) -> dict[str, float]:
        """Scale ONLY bottleneck[-1] so mean E[||z_ctx||_2] over batches equals target_norm."""
        if not (target_norm > 0.0):
            raise ValueError(f"target_norm must be strictly positive, got {target_norm}")
        if not batches:
            raise ValueError("At least one calibration batch is required.")
        was_training = self.online_encoder.training
        self.online_encoder.eval()
        device = self.horizons.device
        try:
            pre_sum = 0.0
            total_n = 0
            for batch in batches:
                with torch.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
                ):
                    z0 = self.online_encoder(
                        batch["context_surface"],
                        batch["context_micro"],
                        surface_mask=batch["surface_mask"],
                    )
                pre_sum += float(z0.float().norm(dim=-1).sum().item())
                total_n += int(z0.shape[0])
            pre_norm = pre_sum / max(total_n, 1)
            if pre_norm <= 1e-12:
                raise RuntimeError("Initial latent norm is zero; cannot calibrate last layer.")
            scale = float(target_norm) / pre_norm
            self.scale_last_layer(scale)
            post_sum = 0.0
            for batch in batches:
                with torch.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
                ):
                    z1 = self.online_encoder(
                        batch["context_surface"],
                        batch["context_micro"],
                        surface_mask=batch["surface_mask"],
                    )
                post_sum += float(z1.float().norm(dim=-1).sum().item())
            post_norm = post_sum / max(total_n, 1)
        finally:
            if was_training:
                self.online_encoder.train()
        return {
            "pre_norm": pre_norm,
            "scale_factor": scale,
            "post_norm": post_norm,
            "num_batches": float(len(batches)),
        }

    @torch.no_grad()
    def update_ema(self, *, step: int | None = None, warmup_steps: int = 250) -> None:
        """Update frozen EMA target encoder weights (with optional early-step warmup)."""
        if self.target_encoder is None:
            return
        decay = self.config.ema_decay
        if step is not None and warmup_steps > 0 and step < warmup_steps:
            frac = float(step) / float(warmup_steps)
            decay = 0.90 + (decay - 0.90) * frac
        online_params = [p.data for p in self.online_encoder.parameters()]
        target_params = [p.data for p in self.target_encoder.parameters()]
        if len(online_params) != len(target_params):
            raise RuntimeError("Online and target encoder parameter counts diverged.")
        if target_params:
            torch._foreach_mul_(target_params, decay)
            torch._foreach_add_(target_params, online_params, alpha=1.0 - decay)

    def train(self, mode: bool = True) -> NAVLAWJEPA:
        """Keep the momentum target deterministic when online dropout is enabled."""
        super().train(mode)
        if self.target_encoder is not None:
            self.target_encoder.eval()
        return self

    def encode_targets(self, future_surface: Tensor, future_micro: Tensor) -> Tensor:
        """Encode ``(B, H, ...)`` unmasked future target states without gradient leakage."""
        encoder = self.target_encoder if self.target_encoder is not None else self.online_encoder
        b, h = future_surface.shape[:2]
        # Each future horizon snapshot is encoded as a length-1 target state
        flat_s = future_surface.reshape(b * h, 1, *future_surface.shape[2:])
        flat_m = future_micro.reshape(b * h, 1, *future_micro.shape[2:])
        if self.target_encoder is not None:
            with torch.no_grad():
                z_tgt: Tensor = encoder(flat_s, flat_m, surface_mask=None)
        else:
            z_tgt = encoder(flat_s, flat_m, surface_mask=None).detach()
        return z_tgt.reshape(b, h, self.config.d_lat)

    def _prepare_har_context(
        self, context_har: Tensor | None, *, batch_size: int, device: torch.device
    ) -> Tensor | None:
        if not self.config.use_har_context:
            return None
        if context_har is None or self.config.modality_mode == "surface_only":
            return torch.zeros((batch_size, 12), device=device, dtype=torch.float32)
        return context_har.to(device=device, dtype=torch.float32)

    def _decode_surfaces(
        self,
        z_ctx: Tensor,
        pred_mean: Tensor,
        context_surface: Tensor,
        surface_mask: Tensor | None,
    ) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        if (
            self.config.use_surface_anchor
            and isinstance(self.surface_head, HardESSVISurfaceHead)
            and self.config.modality_mode != "micro_only"
        ):
            anchor = extract_causal_anchor_theta(context_surface, surface_mask, self.grid)
            w_ctx_hat, ctx_ssvi = self.surface_head(z_ctx, anchor_theta=anchor)
            w_fut_hat, _ = self.surface_head(pred_mean, anchor_theta=anchor)
            return w_ctx_hat, w_fut_hat, ctx_ssvi
        w_ctx_hat, ctx_ssvi = self.surface_head(z_ctx)
        w_fut_hat, _ = self.surface_head(pred_mean)
        return w_ctx_hat, w_fut_hat, ctx_ssvi

    def predict_causal(
        self,
        context_surface: Tensor,
        context_micro: Tensor,
        *,
        surface_mask: Tensor | None = None,
        context_har: Tensor | None = None,
    ) -> dict[str, Any]:
        """Pure causal inference without ever touching future tensors (safe for any batch >= 1)."""
        z_ctx = self.online_encoder(context_surface, context_micro, surface_mask=surface_mask)
        har_in = self._prepare_har_context(
            context_har, batch_size=z_ctx.shape[0], device=z_ctx.device
        )
        z_pred_in = z_ctx
        if har_in is not None and self.har_norm is not None and self.har_ctx_proj is not None:
            z_pred_in = z_ctx + self.har_ctx_proj(self.har_norm(har_in).to(z_ctx.dtype))
        pred = self.predictor(z_pred_in, self.horizons)
        w_ctx_hat, w_fut_hat, ctx_ssvi = self._decode_surfaces(
            z_ctx, pred["pred_mean"], context_surface, surface_mask
        )
        liq_pred = self.liquidity_head(pred["pred_mean"])
        if har_in is not None and self.har_liq_skip is not None:
            with torch.autocast(device_type=z_ctx.device.type, enabled=False):
                har_skip = self.har_liq_skip(har_in).view(
                    z_ctx.shape[0], len(self.config.horizons), 2
                )
                liq_pred = liq_pred.float() + har_skip
        return {
            "z_ctx": z_ctx,
            "pred": pred,
            "w_ctx_hat": w_ctx_hat,
            "w_fut_hat": w_fut_hat,
            "ctx_ssvi": ctx_ssvi,
            "liquidity_pred": liq_pred,
        }

    def forward(
        self,
        context_surface: Tensor,
        context_micro: Tensor,
        future_surface: Tensor,
        future_micro: Tensor,
        *,
        surface_mask: Tensor | None = None,
        future_liquidity_targets: Tensor | None = None,
        context_har: Tensor | None = None,
        reg_weight: Tensor | float | None = None,
    ) -> dict[str, Tensor]:
        """Full multimodal forward pass + all JEPA, no-arbitrage, and auxiliary losses.

        Args:
            context_surface: ``(B, T_ctx, C_surf, N_k, N_tau)``
            context_micro: ``(B, T_ctx, L_sub, C_micro)``
            future_surface: ``(B, H, C_surf, N_k, N_tau)`` (channel 0 = total variance w)
            future_micro: ``(B, H, L_sub, C_micro)``
            surface_mask: optional ``(B, T_ctx, N_k, N_tau)`` visibility mask (1 = visible)
            future_liquidity_targets: optional ``(B, H, 2)`` future (log_rv, log_spread) changes
            context_har: optional ``(B, 12)`` strictly-causal multi-scale HAR context (5m/1h/1d/1w)
        """
        causal = self.predict_causal(
            context_surface,
            context_micro,
            surface_mask=surface_mask,
            context_har=context_har,
        )
        z_ctx = causal["z_ctx"]
        pred = causal["pred"]
        w_ctx_hat = causal["w_ctx_hat"]
        w_fut_hat = causal["w_fut_hat"]
        ctx_ssvi = causal["ctx_ssvi"]
        liq_pred = causal["liquidity_pred"]
        z_tgt = self.encode_targets(future_surface, future_micro)

        # 1. Latent transition loss (ou_gmm vs ou_fixed_cov vs aw2 vs w2 vs mse — ablation A2)
        if self.config.transition_loss == "ou_gmm":
            # Keep stationary scale strictly tied to 1.0 (matching unit-variance regularizer)
            trans_out = self.ou_gmm_loss(
                pred["expert_means"],
                pred["expert_poles"],
                pred["expert_weights"],
                pred["router_gates"],
                self.horizons,
                z_tgt,
                expert_log_scale=None,
            )
            transition_loss = trans_out["loss"]
        elif self.config.transition_loss == "ou_fixed_cov":
            trans_out = self.ou_gmm_loss(
                pred["expert_means"],
                pred["expert_poles"],
                pred["expert_weights"],
                pred["router_gates"],
                self.horizons,
                z_tgt,
                expert_log_scale=None,
                fixed_cov_h=self.get_buffer("fixed_ou_cov_h"),
                fixed_chol_h=self.get_buffer("fixed_ou_chol_h"),
            )
            transition_loss = trans_out["loss"]
        elif self.config.transition_loss == "aw2":
            trans_out = self.aw2_loss(z_ctx, pred["pred_mean"], pred["pred_log_std"], z_tgt)
            transition_loss = trans_out["loss"]
        elif self.config.transition_loss == "w2":
            # Marginal W_2 baseline over batch point clouds per horizon
            w2_terms = [
                sinkhorn_divergence(
                    pred["pred_mean"][:, hi : hi + 1].squeeze(1).unsqueeze(0),
                    z_tgt[:, hi : hi + 1].squeeze(1).unsqueeze(0),
                ).mean()
                for hi in range(z_tgt.shape[1])
            ]
            transition_loss = torch.stack(w2_terms).mean()
            trans_out = {
                "loss": transition_loss,
                "mse_metric": (pred["pred_mean"] - z_tgt).square().mean().detach(),
            }
        elif self.config.transition_loss == "mse":
            transition_loss = (pred["pred_mean"] - z_tgt).square().mean()
            trans_out = {"loss": transition_loss, "mse_metric": transition_loss.detach()}
        else:
            raise ValueError(f"Unknown transition_loss: {self.config.transition_loss!r}")

        # 2. Anti-collapse geometry regularizer (PolarReg vs SIGReg vs RDMReg vs none — A1)
        if self.reg_loss is not None:
            reg_out = self.reg_loss(z_ctx)
            reg_loss_val = reg_out["loss"]
        else:
            reg_loss_val = z_ctx.new_zeros(())
            reg_out = {"loss": reg_loss_val}

        # 3. Hard-projected arbitrage-free surface decoding loss (FP32, masked to observed cells)
        with torch.autocast(device_type=z_ctx.device.type, enabled=False):
            w_ctx_raw = context_surface[:, -1, 0].float()
            w_fut_raw = future_surface[:, :, 0].float()
            ctx_obs = (w_ctx_raw > 1e-6).to(torch.float32)
            fut_obs = (w_fut_raw > 1e-6).to(torch.float32)

            ctx_err = F.smooth_l1_loss(
                torch.log(w_ctx_hat.float()),
                torch.log(w_ctx_raw.clamp_min(1e-7)),
                reduction="none",
            )
            fut_err = F.smooth_l1_loss(
                torch.log(w_fut_hat.float()),
                torch.log(w_fut_raw.clamp_min(1e-7)),
                reduction="none",
            )
            ctx_loss = (ctx_err * ctx_obs).sum() / ctx_obs.sum().clamp_min(1.0)
            fut_loss = (fut_err * fut_obs).sum() / fut_obs.sum().clamp_min(1.0)
            surf_loss = 0.5 * (ctx_loss + fut_loss)

        # 4. Cross-modal underlying liquidity stress readout (RV & spread dry-up)
        if future_liquidity_targets is not None:
            liq_loss = F.smooth_l1_loss(liq_pred.float(), future_liquidity_targets.float())
        else:
            liq_loss = z_ctx.new_zeros(())

        active_polar_weight = self.config.polar_weight if reg_weight is None else reg_weight
        total_loss = (
            self.config.aw2_weight * transition_loss
            + active_polar_weight * reg_loss_val
            + self.config.surface_recon_weight * surf_loss
            + self.config.aux_liquidity_weight * liq_loss
            + self.config.balance_weight * pred["balance_loss"]
        )

        # No-change persistence baseline diagnostic (pred = z_ctx)
        persist_mse = (z_ctx.detach().float().unsqueeze(1) - z_tgt.detach().float()).square().mean()

        return {
            "loss": total_loss,
            "transition_loss": transition_loss.detach(),
            "reg_loss": reg_loss_val.detach(),
            "surface_loss": surf_loss.detach(),
            "liquidity_loss": liq_loss.detach(),
            "balance_loss": pred["balance_loss"].detach(),
            "mse_metric": trans_out["mse_metric"],
            "persist_mse": persist_mse.detach(),
            "z_ctx": z_ctx,
            "z_tgt": z_tgt,
            "pred_mean": pred["pred_mean"],
            "pred_log_std": pred["pred_log_std"],
            "w_ctx_hat": w_ctx_hat,
            "w_fut_hat": w_fut_hat,
            "ssvi_rho": ctx_ssvi["rho"].detach(),
            "liquidity_pred": liq_pred,
            "critical_slowing_rate": pred["critical_slowing_rate"].detach(),
            "router_entropy": pred["router_entropy"].detach(),
            "propagator_kernel": pred["propagator_kernel"].detach(),
            "mean_latent_norm": z_ctx.norm(dim=-1).mean().detach(),
            **(
                {"ou_cov_h": trans_out["cov_h"], "ou_chol_h": trans_out["chol_h"]}
                if "cov_h" in trans_out and "chol_h" in trans_out
                else {}
            ),
        }


def count_parameters(module: nn.Module, *, trainable_only: bool = True) -> int:
    """Count scalar parameters in a PyTorch module."""
    return sum(p.numel() for p in module.parameters() if (not trainable_only or p.requires_grad))
