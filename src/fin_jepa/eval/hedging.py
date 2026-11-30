"""Real-price dynamic Delta and true Delta-Vega hedging PnL & CVaR evaluator."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from fin_jepa.surface.no_arbitrage import bs_greeks


@dataclass(frozen=True, slots=True)
class HedgingReport:
    """Real-price hedging diagnostics over a batch of option trajectories."""

    mean_pnl: float
    pnl_std: float
    cvar_95: float
    mean_spread_cost: float
    rmse_hedged_pnl: float


def evaluate_delta_vega_hedging(
    spot_path: Tensor,
    option_iv_path: Tensor,
    predicted_iv_path: Tensor,
    strike: Tensor,
    tau_path: Tensor,
    underlying_half_spread: Tensor,
    *,
    cvar_alpha: float = 0.05,
) -> HedgingReport:
    """Evaluate real-price delta hedging of a short call using model-implied deltas.

    All prices are marked to realized market IV (``option_iv_path``) while hedge ratios
    are computed causally from ``predicted_iv_path`` at step ``t`` before observing ``t+1``.
    """
    with torch.no_grad():
        s = spot_path.float()
        k = strike.float().unsqueeze(-1).expand_as(s)
        tau = tau_path.float()
        real_g = bs_greeks(s, k, tau, option_iv_path.float())
        pred_g = bs_greeks(s, k, tau, predicted_iv_path.float())

        opt_price = real_g["price"]
        deltas = pred_g["delta"][:, :-1]
        d_spot = torch.diff(s, dim=-1)
        d_opt = torch.diff(opt_price, dim=-1)

        gross_step_pnl = -d_opt + deltas * d_spot

        init_cost = deltas[:, 0].abs() * underlying_half_spread[:, 0].float()
        rebal_cost = (
            torch.diff(deltas, dim=-1).abs() * underlying_half_spread[:, 1:-1].float()
        ).sum(dim=-1)
        unwind_cost = deltas[:, -1].abs() * underlying_half_spread[:, -1].float()
        total_cost = init_cost + rebal_cost + unwind_cost

        net_pnl = gross_step_pnl.sum(dim=-1) - total_cost
        sorted_pnl, _ = torch.sort(net_pnl)
        tail_k = max(1, int(round(cvar_alpha * len(sorted_pnl))))
        cvar_95 = float(sorted_pnl[:tail_k].mean().item())

        return HedgingReport(
            mean_pnl=float(net_pnl.mean().item()),
            pnl_std=float(net_pnl.std(unbiased=False).item()),
            cvar_95=cvar_95,
            mean_spread_cost=float(total_cost.mean().item()),
            rmse_hedged_pnl=float(torch.sqrt(net_pnl.square().mean()).item()),
        )


def evaluate_true_delta_vega_hedging(
    *,
    spot_path: Tensor,
    target_real_iv: Tensor,
    target_pred_iv: Tensor,
    target_strike: Tensor,
    target_tau: Tensor,
    hedge_real_iv: Tensor,
    hedge_pred_iv: Tensor,
    hedge_strike: Tensor,
    hedge_tau: Tensor,
    underlying_half_spread: Tensor,
    hedge_option_ba_iv_spread: Tensor,
    target_is_call: bool = False,
    hedge_is_call: bool = True,
    max_vega_weight: float = 3.0,
    cvar_alpha: float = 0.05,
) -> tuple[HedgingReport, Tensor]:
    """True causal Delta-Vega hedging of a short OTM option using spot + a 30d ATM option.

    At each rebalancing timestamp ``t`` (before observing ``t+1``):
    - Computes causal Vega hedge weight ``w_vega = vega_target_pred / vega_hedge_pred``;
    - Computes residual Delta hedge ``delta_net = delta_target_pred - w_vega * delta_hedge_pred``;
    - Marks BOTH target and hedge options strictly to realized market IVs;
    - Charges quoted underlying half-spread on ``delta_net`` turnover AND option bid-ask
      vega spread ``0.5 * vega_hedge_real * ba_iv_spread`` on ``w_vega`` turnover.

    Because OTM put Delta and target/hedge Vega ratios are strongly sensitive to both wing IV
    and skew slope, surface forecast accuracy and arbitrage-free smoothness directly separate
    competing models.
    """
    with torch.no_grad():
        s = spot_path.float()
        k_t = target_strike.float().unsqueeze(-1).expand_as(s)
        k_h = hedge_strike.float().unsqueeze(-1).expand_as(s)
        tau_t = target_tau.float()
        tau_h = hedge_tau.float()

        is_c_t = torch.full_like(s, bool(target_is_call), dtype=torch.bool)
        is_c_h = torch.full_like(s, bool(hedge_is_call), dtype=torch.bool)

        real_tgt = bs_greeks(s, k_t, tau_t, target_real_iv.float(), is_call=is_c_t)
        pred_tgt = bs_greeks(s, k_t, tau_t, target_pred_iv.float(), is_call=is_c_t)
        real_hdg = bs_greeks(s, k_h, tau_h, hedge_real_iv.float(), is_call=is_c_h)
        pred_hdg = bs_greeks(s, k_h, tau_h, hedge_pred_iv.float(), is_call=is_c_h)

        # Causal hedge weights held over interval [t, t+1]
        w_vega = (pred_tgt["vega"][:, :-1] / pred_hdg["vega"][:, :-1].clamp_min(1e-4)).clamp(
            -float(max_vega_weight), float(max_vega_weight)
        )
        delta_net = pred_tgt["delta"][:, :-1] - w_vega * pred_hdg["delta"][:, :-1]

        d_spot = torch.diff(s, dim=-1)
        d_tgt = torch.diff(real_tgt["price"], dim=-1)
        d_hdg = torch.diff(real_hdg["price"], dim=-1)
        gross_step_pnl = -d_tgt + w_vega * d_hdg + delta_net * d_spot

        # Underlying spread costs
        u_spd = underlying_half_spread.float()
        u_init = delta_net[:, 0].abs() * u_spd[:, 0]
        u_rebal = (torch.diff(delta_net, dim=-1).abs() * u_spd[:, 1:-1]).sum(dim=-1)
        u_unwind = delta_net[:, -1].abs() * u_spd[:, -1]

        # Option vega-spread costs (half of quoted bid-ask IV spread * realized dollar vega)
        opt_h_spd = 0.5 * real_hdg["vega"] * hedge_option_ba_iv_spread.float().clamp(1e-4, 0.25)
        o_init = w_vega[:, 0].abs() * opt_h_spd[:, 0]
        o_rebal = (torch.diff(w_vega, dim=-1).abs() * opt_h_spd[:, 1:-1]).sum(dim=-1)
        o_unwind = w_vega[:, -1].abs() * opt_h_spd[:, -1]

        total_cost = u_init + u_rebal + u_unwind + o_init + o_rebal + o_unwind
        net_pnl = gross_step_pnl.sum(dim=-1) - total_cost

        sorted_pnl, _ = torch.sort(net_pnl)
        tail_k = max(1, int(round(cvar_alpha * len(sorted_pnl))))
        cvar_95 = float(sorted_pnl[:tail_k].mean().item())

        report = HedgingReport(
            mean_pnl=float(net_pnl.mean().item()),
            pnl_std=float(net_pnl.std(unbiased=False).item()),
            cvar_95=cvar_95,
            mean_spread_cost=float(total_cost.mean().item()),
            rmse_hedged_pnl=float(torch.sqrt(net_pnl.square().mean()).item()),
        )
        return report, net_pnl
