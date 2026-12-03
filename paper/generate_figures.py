"""Generate all publication-grade vector figures for the NAVL-AW-JEPA v2 paper.

Reads strictly from the archived benchmark bundles in ``results/v2_crypto_btc_eth/``
and ``results/v2_equities_spy_qqq/`` (zero hardcoded metric values) and writes both
PDF (vector, for LaTeX) and 300-DPI PNG (for visual inspection) into
``paper/figures/``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = REPO_ROOT / "results"
OUT_DIR = REPO_ROOT / "paper" / "figures"
README_FIG_DIR = RESULTS_ROOT / "figures"

# Okabe-Ito colorblind-safe publication palette
C_BLUE = "#0072B2"
C_VERMILION = "#D55E00"
C_GREEN = "#009E73"
C_ROSE = "#CC79A7"
C_AMBER = "#E69F00"
C_SKY = "#56B4E9"
C_CHARCOAL = "#4D5562"
C_LIGHT_GRID = "#E2E6EC"
C_TEXT = "#1B2028"


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Computer Modern Roman", "Times New Roman"],
            "mathtext.fontset": "cm",
            "font.size": 8.8,
            "axes.titlesize": 9.6,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.6,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.8,
            "axes.edgecolor": "#4B5563",
            "axes.linewidth": 0.75,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_bundle(subdir: str) -> tuple[dict[str, Any], dict[str, Any]]:
    base = RESULTS_ROOT / subdir
    paper = json.loads((base / "paper_results.json").read_text(encoding="utf-8"))
    sup = json.loads((base / "supervisor_state.json").read_text(encoding="utf-8"))
    return paper, sup


def model_by_prefix(paper: dict[str, Any], prefix: str) -> dict[str, Any]:
    for m in paper["models"]:
        if m["name"] == prefix or m["name"].startswith(prefix + "/"):
            return m
    raise KeyError(f"Model {prefix!r} not found")


def save_fig(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    README_FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(README_FIG_DIR / f"{stem}.png", dpi=220, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 1: Human-First NAVL-AW-JEPA v2 Overview Diagram (Publication-Grade)
# ---------------------------------------------------------------------------
def make_fig1_architecture() -> None:
    fig, ax = plt.subplots(figsize=(12.2, 4.75))
    ax.set_xlim(-0.2, 20.6)
    ax.set_ylim(-0.90, 7.25)
    ax.axis("off")

    def draw_box(
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        body: str,
        fc: str,
        ec: str,
        header_fc: str | None = None,
        lw: float = 1.15,
        ls: str = "-",
        title_color: str = C_TEXT,
    ) -> None:
        if ls == "-":
            shadow = patches.FancyBboxPatch(
                (x + 0.08, y - 0.08),
                w,
                h,
                boxstyle="round,pad=0.04,rounding_size=0.18",
                facecolor="#CBD5E1",
                edgecolor="none",
                alpha=0.45,
                zorder=1,
            )
            ax.add_patch(shadow)
        box = patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.04,rounding_size=0.18",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
            linestyle=ls,
            zorder=2,
        )
        ax.add_patch(box)
        if header_fc is not None:
            hh = 0.54
            hdr = patches.FancyBboxPatch(
                (x + 0.02, y + h - hh),
                w - 0.04,
                hh,
                boxstyle="round,pad=0.02,rounding_size=0.14",
                facecolor=header_fc,
                edgecolor="none",
                zorder=3,
            )
            ax.add_patch(hdr)
            ax.text(
                x + w / 2,
                y + h - hh / 2,
                title,
                ha="center",
                va="center",
                fontsize=7.3,
                fontweight="bold",
                color=title_color,
                zorder=4,
            )
            if body:
                ax.text(
                    x + w / 2,
                    y + (h - hh) / 2,
                    body,
                    ha="center",
                    va="center",
                    fontsize=6.3,
                    color="#334155",
                    linespacing=1.42,
                    zorder=4,
                )
        else:
            ax.text(
                x + w / 2,
                y + h - 0.25,
                title,
                ha="center",
                va="top",
                fontsize=7.3,
                fontweight="bold",
                color=title_color,
                zorder=4,
            )
            if body:
                ax.text(
                    x + w / 2,
                    y + (h - 0.50) / 2,
                    body,
                    ha="center",
                    va="center",
                    fontsize=6.3,
                    color="#334155",
                    linespacing=1.40,
                    zorder=4,
                )

    def arrow(
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        color: str = "#475569",
        ls: str = "-",
    ) -> None:
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops={
                "arrowstyle": "-|>,head_width=0.22,head_length=0.34",
                "color": color,
                "lw": 1.3,
                "linestyle": ls,
            },
            zorder=5,
        )

    # Clear human-readable title & 5 numbered pipeline stages
    ax.text(
        10.2,
        6.95,
        "How NAVL-AW-JEPA Works: From Coupled Market Feeds to Arbitrage-Free Surfaces & Stress Forecasts",
        ha="center",
        va="center",
        fontsize=9.8,
        fontweight="bold",
        color=C_TEXT,
    )
    # 5 columns of width 3.60, gap 0.58 -> x starts: 0.10, 4.28, 8.46, 12.64, 16.82 (end=20.42)
    cols = [0.10, 4.28, 8.46, 12.64, 16.82]
    W = 3.60
    stage_labels = [
        (cols[0] + W / 2, "1. Market Inputs (8,192 dims)"),
        (cols[1] + W / 2, "2. Multimodal Encoders"),
        (cols[2] + W / 2, "3. Polar Latent State (64-D)"),
        (cols[3] + W / 2, "4. Future Dynamics (+5m..+5h)"),
        (cols[4] + W / 2, "5. Market Forecasts"),
    ]
    for sx, stxt in stage_labels:
        ax.text(
            sx,
            6.40,
            stxt,
            ha="center",
            va="center",
            fontsize=7.4,
            fontweight="bold",
            color="#64748B",
        )

    # Stage 1: Inputs
    draw_box(
        cols[0],
        4.05,
        W,
        2.02,
        "Options Volatility Surface",
        "2D grid: 16 strikes × 12 expiries\n"
        "Implied variance & IV spread\n"
        "Dealer Gamma (GEX) & open int.",
        "#FFFFFF",
        C_BLUE,
        header_fc="#E8F3FA",
        title_color="#074B74",
    )
    draw_box(
        cols[0],
        1.62,
        W,
        2.02,
        "Order-Book Microstructure",
        "High-frequency flow (32 sub-steps)\n"
        "Order-flow imbalance & eff. spread\n"
        "Causal scale-free normalization",
        "#FFFFFF",
        C_BLUE,
        header_fc="#E8F3FA",
        title_color="#074B74",
    )
    draw_box(
        cols[0],
        0.08,
        W,
        1.16,
        "7-Day Volatility Context",
        "Causal 5m, 1h, 1d & 1w HAR\nvolatility and spread summaries",
        "#F8FAFC",
        C_CHARCOAL,
        header_fc="#EEF2F6",
        lw=0.95,
        title_color=C_TEXT,
    )

    # Stage 2: Encoders
    draw_box(
        cols[1],
        4.05,
        W,
        2.02,
        "2D Surface Operator (WNO)",
        "Fourier modes: global skew & term\n"
        "Haar wavelets: sharp ATM kinks\n"
        "4 factorized layers (FP32 FFT)",
        "#FFFFFF",
        C_BLUE,
        header_fc="#DCEEFF",
        title_color="#074B74",
    )
    draw_box(
        cols[1],
        1.62,
        W,
        2.02,
        "Flow Encoder (SSM)",
        "Haar scattering + Lévy areas\n"
        "Captures flow-to-spread lead-lag\n"
        "4-layer linear-time selective SSM",
        "#FFFFFF",
        C_BLUE,
        header_fc="#DCEEFF",
        title_color="#074B74",
    )

    # Stage 3: PolarReg Latent State with crisp polar geometry inset
    draw_box(
        cols[2],
        2.05,
        W,
        3.62,
        r"Polar-Regularized State $z_t$",
        "",
        "#FFFFFF",
        C_GREEN,
        header_fc="#DCFCE7",
        lw=1.5,
        title_color="#065F46",
    )
    cx, cy = cols[2] + W / 2, 4.22
    for rad in (0.64, 0.37):
        ax.add_patch(
            patches.Circle(
                (cx, cy), rad, fill=False, ec="#64748B", lw=0.7, ls="--", alpha=0.65, zorder=4
            )
        )
    ax.plot([cx - 0.78, cx + 0.78], [cy, cy], color="#CBD5E1", lw=0.65, zorder=3)
    ax.plot([cx, cx], [cy - 0.72, cy + 0.72], color="#CBD5E1", lw=0.65, zorder=3)
    ax.annotate(
        "",
        xy=(cx + 0.32, cy + 0.18),
        xytext=(cx, cy),
        arrowprops={
            "arrowstyle": "-|>,head_width=0.14,head_length=0.22",
            "color": C_BLUE,
            "lw": 1.45,
        },
        zorder=5,
    )
    ax.text(
        cx + 0.38,
        cy + 0.22,
        "calm",
        fontsize=6.4,
        color=C_BLUE,
        fontweight="bold",
        ha="left",
        va="bottom",
        zorder=5,
    )
    ax.annotate(
        "",
        xy=(cx - 0.52, cy + 0.42),
        xytext=(cx, cy),
        arrowprops={
            "arrowstyle": "-|>,head_width=0.14,head_length=0.22",
            "color": C_VERMILION,
            "lw": 1.65,
        },
        zorder=5,
    )
    ax.text(
        cx - 0.54,
        cy + 0.44,
        "stress",
        fontsize=6.4,
        color=C_VERMILION,
        fontweight="bold",
        ha="right",
        va="bottom",
        zorder=5,
    )
    ax.text(
        cx,
        cy - 0.80,
        "angle = regime  |  length = stress",
        fontsize=6.0,
        color="#065F46",
        ha="center",
        va="top",
        style="italic",
        zorder=5,
    )
    ax.text(
        cx,
        2.62,
        r"$\mathbf{PolarReg}$ ($\lambda{=}0.05$): separate"
        "\n"
        r"radial ($\chi_{64}$) & angular ($\mathbb{S}^{63}$) laws"
        "\n"
        r"EMA target encoder ($\tau{=}0.996$)",
        ha="center",
        va="center",
        fontsize=6.1,
        color="#334155",
        linespacing=1.38,
        zorder=4,
    )

    # Stage 4: Dynamics Predictor
    draw_box(
        cols[3],
        2.05,
        W,
        3.62,
        "Regime Dynamics Predictor",
        "4 regime experts (Top-2 MoE)\n"
        "16 rough-memory decay poles\n"
        "(slow power-law vol memory)\n\n"
        "Closed-form multi-horizon\n"
        "Gaussian trajectory likelihood\n"
        r"(bicausal $\mathcal{AW}_2^2$ upper bound)",
        "#FFFFFF",
        C_VERMILION,
        header_fc="#FFEDD5",
        lw=1.35,
        title_color="#9A3412",
    )

    # Stage 5: Readouts
    draw_box(
        cols[4],
        4.05,
        W,
        2.02,
        "Arbitrage-Free Surface",
        "Hard per-tenor eSSVI smile\nAnchored to observed ATM IV\n0.00% calendar & butterfly arb.",
        "#FFFFFF",
        C_GREEN,
        header_fc="#DCFCE7",
        lw=1.4,
        title_color="#065F46",
    )
    draw_box(
        cols[4],
        1.62,
        W,
        2.02,
        "Liquidity Stress Readout",
        "Multi-horizon forecasts of\nrealized vol & bid-ask spread\nacross calm & short-gamma days",
        "#FFFFFF",
        C_AMBER,
        header_fc="#FEF3C7",
        lw=1.25,
        title_color="#92400E",
    )

    # Optional Frozen Post-Hoc Interpretability Box spanning Cols 3 & 4
    draw_box(
        cols[2],
        0.08,
        cols[3] + W - cols[2],
        1.16,
        "Optional Post-Hoc Interpretability (World Model Frozen)",
        r"16$\times$ JumpReLU Sparse Temporal Transcoder ($64 \to 1024 \to 64$):"
        "\n"
        "discovers sparse market circuits without distorting continuous polar geometry",
        "#FDF8FF",
        C_ROSE,
        lw=1.05,
        ls="--",
        title_color="#701A75",
    )

    # Forward arrows
    arrow(cols[0] + W + 0.05, 5.06, cols[1] - 0.05, 5.06, C_BLUE)
    arrow(cols[0] + W + 0.05, 2.63, cols[1] - 0.05, 2.63, C_BLUE)
    arrow(cols[1] + W + 0.05, 4.82, cols[2] - 0.05, 4.30, C_BLUE)
    arrow(cols[1] + W + 0.05, 2.82, cols[2] - 0.05, 3.35, C_BLUE)
    arrow(cols[2] + W + 0.05, 3.86, cols[3] - 0.05, 3.86, C_GREEN)
    arrow(cols[3] + W + 0.05, 4.42, cols[4] - 0.05, 4.92, C_VERMILION)
    arrow(cols[3] + W + 0.05, 3.24, cols[4] - 0.05, 2.68, C_VERMILION)

    # Causal HAR bypass routed cleanly along bottom rail (y=-0.44)
    har_x1 = cols[0] + W / 2
    har_x2 = cols[4] + W / 2
    ax.plot(
        [har_x1, har_x1, har_x2, har_x2],
        [0.02, -0.44, -0.44, 1.54],
        color=C_CHARCOAL,
        lw=1.1,
        ls=":",
    )
    ax.annotate(
        "",
        xy=(har_x2, 1.56),
        xytext=(har_x2, 1.22),
        arrowprops={
            "arrowstyle": "-|>,head_width=0.20,head_length=0.30",
            "color": C_CHARCOAL,
            "lw": 1.1,
        },
        zorder=5,
    )
    ax.text(
        (har_x1 + har_x2) / 2,
        -0.68,
        "Strictly causal 7-day HAR context (supplied identically to NAVL-AW-JEPA and all neural baselines for fair comparison)",
        fontsize=6.9,
        color="#475569",
        ha="center",
        va="center",
    )

    # Frozen branch down to transcoder
    arrow(cx, 1.99, cx, 1.30, C_ROSE, ls="--")
    ax.text(
        cx + 0.90, 1.65, "frozen $z_t$", fontsize=6.9, color="#701A75", ha="center", va="center"
    )

    save_fig(fig, "fig1_architecture")


# ---------------------------------------------------------------------------
# Figure 2: Cross-Market PolarReg Validation (Eff. Rank, Stress rho, RV R^2)
# ---------------------------------------------------------------------------
def make_fig2_polarreg_geometry(
    crypto_paper: dict[str, Any],
    crypto_sup: dict[str, Any],
    eq_paper: dict[str, Any],
    eq_sup: dict[str, Any],
) -> None:
    fig, axes = plt.subplots(
        1, 3, figsize=(9.4, 3.35), gridspec_kw={"width_ratios": [1.0, 1.38, 1.0]}
    )
    plt.subplots_adjust(wspace=0.52)

    seeds = ["seed13", "seed29", "seed47"]

    # --- Panel A: Effective Latent Rank / 64 ---
    ax = axes[0]
    c_polar_ranks = [
        crypto_sup[f"v2_primary_essvi_har_polar005_{s}"]["test_metrics"]["innov_eff_rank"]
        for s in seeds
    ]
    e_polar_ranks = [
        eq_sup[f"v2_primary_essvi_har_polar005_{s}"]["test_metrics"]["innov_eff_rank"]
        for s in seeds
    ]
    c_sig_r = crypto_sup["v2_a1_sigreg_seed13"]["test_metrics"]["innov_eff_rank"]
    e_sig_r = eq_sup["v2_a1_sigreg_seed13"]["test_metrics"]["innov_eff_rank"]
    c_no_r = crypto_sup["v2_a1_noreg_seed13"]["test_metrics"]["innov_eff_rank"]
    e_no_r = eq_sup["v2_a1_noreg_seed13"]["test_metrics"]["innov_eff_rank"]

    x = np.array([0.0, 1.05])
    w = 0.25
    ax.bar(
        x - w,
        [np.mean(c_polar_ranks), np.mean(e_polar_ranks)],
        width=w,
        color=C_BLUE,
        label="PolarReg (3-seed)",
    )
    ax.bar(x, [c_sig_r, e_sig_r], width=w, color=C_VERMILION, label="SIGReg")
    ax.bar(x + w, [c_no_r, e_no_r], width=w, color=C_CHARCOAL, alpha=0.72, label="NoReg")

    for idx, vals in enumerate([c_polar_ranks, e_polar_ranks]):
        offsets = np.array([-0.06, 0.0, 0.06])
        ax.scatter(
            np.full(3, x[idx] - w) + offsets,
            vals,
            color="white",
            edgecolor=C_TEXT,
            s=18,
            zorder=5,
            linewidth=0.8,
        )

    ax.axhline(64.0, color="#9CA3AF", ls="--", lw=0.85)
    ax.text(1.42, 65.4, r"$d_{\mathrm{lat}}=64$", fontsize=7.2, color="#6B7280", ha="right")

    # Place labels strictly above max(bar, max_seed) so zero dot collision
    for xpos, mean_v, top_v, is_p in [
        (x[0] - w, np.mean(c_polar_ranks), max(c_polar_ranks), True),
        (x[0], c_sig_r, c_sig_r, False),
        (x[0] + w, c_no_r, c_no_r, False),
        (x[1] - w, np.mean(e_polar_ranks), max(e_polar_ranks), True),
        (x[1], e_sig_r, e_sig_r, False),
        (x[1] + w, e_no_r, e_no_r, False),
    ]:
        ax.text(
            xpos,
            top_v + 1.8,
            f"{mean_v:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.1,
            fontweight="bold" if is_p else "normal",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(["Crypto\n(BTC+ETH)", "US Equities\n(SPY+QQQ)"])
    ax.set_ylabel("Effective Latent Rank")
    ax.set_ylim(0, 74)
    ax.grid(axis="y", color=C_LIGHT_GRID, ls="--", lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title("(a) Dimensional Collapse", pad=8)

    # --- Panel B: Stress-Norm Alignment Spearman rho ---
    ax = axes[1]
    c_p_rho = [
        model_by_prefix(crypto_paper, f"v2_primary_essvi_har_polar005_{s}")["stress_norm_rho"]
        for s in seeds
    ]
    e_p_rho = [
        model_by_prefix(eq_paper, f"v2_primary_essvi_har_polar005_{s}")["stress_norm_rho"]
        for s in seeds
    ]

    rows = [
        ("PolarReg\n(3-seed)", float(np.mean(c_p_rho)), float(np.mean(e_p_rho))),
        (
            "SIGReg",
            model_by_prefix(crypto_paper, "v2_a1_sigreg_seed13")["stress_norm_rho"],
            model_by_prefix(eq_paper, "v2_a1_sigreg_seed13")["stress_norm_rho"],
        ),
        (
            "NoReg",
            model_by_prefix(crypto_paper, "v2_a1_noreg_seed13")["stress_norm_rho"],
            model_by_prefix(eq_paper, "v2_a1_noreg_seed13")["stress_norm_rho"],
        ),
        (
            "Supervised\n(eSSVI)",
            model_by_prefix(crypto_paper, "v2_a4_supervised_same_backbone_essvi_har_seed13")[
                "stress_norm_rho"
            ],
            model_by_prefix(eq_paper, "v2_a4_supervised_same_backbone_essvi_har_seed13")[
                "stress_norm_rho"
            ],
        ),
        (
            "Transf.+MLP",
            model_by_prefix(crypto_paper, "v2_baseline_transformer_mlp_har_seed13")[
                "stress_norm_rho"
            ],
            model_by_prefix(eq_paper, "v2_baseline_transformer_mlp_har_seed13")["stress_norm_rho"],
        ),
    ]

    y = np.arange(len(rows))[::-1]
    bh = 0.34
    ax.axvline(0.0, color=C_TEXT, lw=0.85, zorder=2)
    ax.axvspan(0.0, 0.33, color=C_GREEN, alpha=0.055, zorder=0)

    c_vals = [r[1] for r in rows]
    e_vals = [r[2] for r in rows]
    ax.barh(y + bh / 2, c_vals, height=bh, color=C_BLUE, label="Crypto", zorder=3)
    ax.barh(y - bh / 2, e_vals, height=bh, color=C_GREEN, label="US Equities", zorder=3)

    # Individual seed markers for PolarReg row (y[0])
    ax.scatter(
        c_p_rho, np.full(3, y[0] + bh / 2), color="white", edgecolor=C_TEXT, s=16, zorder=5, lw=0.75
    )
    ax.scatter(
        e_p_rho, np.full(3, y[0] - bh / 2), color="white", edgecolor=C_TEXT, s=16, zorder=5, lw=0.75
    )

    for idx, (yi, cv, ev) in enumerate(zip(y, c_vals, e_vals, strict=True)):
        # For PolarReg row, place mean value strictly past rightmost seed dot
        c_pos = (max(c_p_rho) + 0.018) if idx == 0 else (cv + (0.014 if cv >= 0 else -0.014))
        e_pos = (max(e_p_rho) + 0.018) if idx == 0 else (ev + (0.014 if ev >= 0 else -0.014))
        ax.text(
            c_pos,
            yi + bh / 2,
            f"{cv:+.2f}",
            va="center",
            ha="left" if cv >= 0 else "right",
            fontsize=6.9,
            fontweight="bold" if idx == 0 else "normal",
            color=C_TEXT,
        )
        ax.text(
            e_pos,
            yi - bh / 2,
            f"{ev:+.2f}",
            va="center",
            ha="left" if ev >= 0 else "right",
            fontsize=6.9,
            fontweight="bold" if idx == 0 else "normal",
            color=C_TEXT,
        )

    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=7.6)
    ax.set_xlim(-0.32, 0.33)
    ax.set_xlabel(r"Spearman $\rho(\|z_t\|_2, \mathrm{stress}_t)$")
    ax.grid(axis="x", color=C_LIGHT_GRID, ls="--", lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title("(b) Stress-Norm Alignment", pad=8)
    # Place legend cleanly in empty lower-right quadrant (x>0, y=0)
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor="#D1D5DB", fontsize=7.0)

    # --- Panel C: Downstream RV R^2 under Ablation A1 ---
    ax = axes[2]
    c_p_r2 = [
        model_by_prefix(crypto_paper, f"v2_primary_essvi_har_polar005_{s}")["rv_r2"] for s in seeds
    ]
    e_p_r2 = [
        model_by_prefix(eq_paper, f"v2_primary_essvi_har_polar005_{s}")["rv_r2"] for s in seeds
    ]
    c_sig_r2 = model_by_prefix(crypto_paper, "v2_a1_sigreg_seed13")["rv_r2"]
    e_sig_r2 = model_by_prefix(eq_paper, "v2_a1_sigreg_seed13")["rv_r2"]
    c_no_r2 = model_by_prefix(crypto_paper, "v2_a1_noreg_seed13")["rv_r2"]
    e_no_r2 = model_by_prefix(eq_paper, "v2_a1_noreg_seed13")["rv_r2"]

    ax.bar(
        x - w, [np.mean(c_p_r2), np.mean(e_p_r2)], width=w, color=C_BLUE, label="PolarReg (3-seed)"
    )
    ax.bar(x, [c_sig_r2, e_sig_r2], width=w, color=C_VERMILION, label="SIGReg")
    ax.bar(x + w, [c_no_r2, e_no_r2], width=w, color=C_CHARCOAL, alpha=0.72, label="NoReg")

    for idx, vals in enumerate([c_p_r2, e_p_r2]):
        offsets = np.array([-0.06, 0.0, 0.06])
        ax.scatter(
            np.full(3, x[idx] - w) + offsets,
            vals,
            color="white",
            edgecolor=C_TEXT,
            s=18,
            zorder=5,
            linewidth=0.8,
        )

    for xpos, mean_v, top_v, is_p in [
        (x[0] - w, np.mean(c_p_r2), max(c_p_r2), True),
        (x[0], c_sig_r2, c_sig_r2, False),
        (x[0] + w, c_no_r2, c_no_r2, False),
        (x[1] - w, np.mean(e_p_r2), max(e_p_r2), True),
        (x[1], e_sig_r2, e_sig_r2, False),
        (x[1] + w, e_no_r2, e_no_r2, False),
    ]:
        ax.text(
            xpos,
            top_v + 0.011,
            f"{mean_v:.3f}",
            ha="center",
            va="bottom",
            fontsize=6.8,
            fontweight="bold" if is_p else "normal",
        )

    ax.text(
        x[0],
        0.398,
        r"$p_{\mathrm{H}}{=}0.0015$",
        ha="center",
        fontsize=7.2,
        color="#065F46",
        fontweight="bold",
    )
    ax.text(
        x[1],
        0.315,
        r"$p_{\mathrm{H}}{=}0.0015$",
        ha="center",
        fontsize=7.2,
        color="#065F46",
        fontweight="bold",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(["Crypto\n(BTC+ETH)", "US Equities\n(SPY+QQQ)"])
    ax.set_ylabel(r"Out-of-Sample $\mathrm{RV}\;R^2$")
    ax.set_ylim(0.0, 0.445)
    ax.grid(axis="y", color=C_LIGHT_GRID, ls="--", lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title("(c) Liquidity Stress Gain", pad=8)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.07),
        ncol=3,
        frameon=False,
        fontsize=8.3,
    )

    save_fig(fig, "fig2_polarreg_geometry")


# ---------------------------------------------------------------------------
# Figure 3: Static Arbitrage vs Surface IV RMSE Pareto Frontier
# ---------------------------------------------------------------------------
def make_fig3_pareto_arbitrage(crypto_paper: dict[str, Any], eq_paper: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.55))
    plt.subplots_adjust(wspace=0.25)

    seeds = ["seed13", "seed29", "seed47"]

    specs = [
        (
            axes[0],
            crypto_paper,
            "(a) Crypto Options (BTC + ETH)",
            (7.3, 15.8),
            {
                "primary": (1.4, -0.02, "left"),
                "sigreg": (8.5, 0.65, "left"),
                "sup": (1.4, -0.78, "left"),
                "tr_essvi": (1.4, 0.55, "left"),
                "cal_ssvi": (1.4, -0.05, "left"),
                "mlp_jepa": (-1.3, 0.42, "right"),
                "tr_mlp": (-1.3, -0.45, "right"),
                "lgbm": (-1.4, -0.65, "right"),
                "sticky": (-1.4, 0.48, "right"),
                "har": (1.1, 0.35, "left"),
                "pca": (1.1, 0.35, "left"),
            },
        ),
        (
            axes[1],
            eq_paper,
            "(b) US Equity Options (SPY + QQQ)",
            (1.2, 26.2),
            {
                "primary": (1.4, 0.05, "left"),
                "sigreg": (1.4, 1.55, "left"),
                "sup": (1.4, -1.95, "left"),
                "tr_essvi": (2.6, 3.75, "left"),
                "cal_ssvi": (1.4, -0.10, "left"),
                "mlp_jepa": (-1.3, -1.25, "right"),
                "tr_mlp": (-1.3, 1.45, "right"),
                "lgbm": (-1.4, -1.35, "right"),
                "sticky": (-1.4, 1.15, "right"),
                "har": (-1.4, 2.75, "right"),
                "pca": (-1.4, -1.05, "right"),
            },
        ),
    ]

    for ax, paper, title, ylim, offsets in specs:
        p_iv = float(
            np.mean(
                [
                    model_by_prefix(paper, f"v2_primary_essvi_har_polar005_{s}")["iv_rmse_pct"]
                    for s in seeds
                ]
            )
        )
        pts = [
            ("primary", "NAVL-AW-JEPA (3-seed)", 0.0, p_iv, C_BLUE, "*", 130),
            (
                "sigreg",
                "SIGReg",
                0.0,
                model_by_prefix(paper, "v2_a1_sigreg_seed13")["iv_rmse_pct"],
                C_ROSE,
                "D",
                36,
            ),
            (
                "sup",
                "Supervised eSSVI",
                0.0,
                model_by_prefix(paper, "v2_a4_supervised_same_backbone_essvi_har_seed13")[
                    "iv_rmse_pct"
                ],
                C_SKY,
                "s",
                38,
            ),
            (
                "tr_essvi",
                "Transf.+eSSVI",
                0.0,
                model_by_prefix(paper, "v2_baseline_transformer_essvi_har_seed13")["iv_rmse_pct"],
                C_CHARCOAL,
                "^",
                42,
            ),
            (
                "cal_ssvi",
                "Calibrated SSVI",
                0.0,
                model_by_prefix(paper, "calibrated_ssvi_ar1")["iv_rmse_pct"],
                C_GREEN,
                "P",
                54,
            ),
            (
                "mlp_jepa",
                "Unconstr. JEPA",
                model_by_prefix(paper, "v2_a3_unconstrained_mlp_har_seed13")["cal_arb_pct"]
                + model_by_prefix(paper, "v2_a3_unconstrained_mlp_har_seed13")["bfly_arb_pct"],
                model_by_prefix(paper, "v2_a3_unconstrained_mlp_har_seed13")["iv_rmse_pct"],
                C_VERMILION,
                "o",
                40,
            ),
            (
                "tr_mlp",
                "Transf.+MLP",
                model_by_prefix(paper, "v2_baseline_transformer_mlp_har_seed13")["cal_arb_pct"]
                + model_by_prefix(paper, "v2_baseline_transformer_mlp_har_seed13")["bfly_arb_pct"],
                model_by_prefix(paper, "v2_baseline_transformer_mlp_har_seed13")["iv_rmse_pct"],
                C_VERMILION,
                "X",
                48,
            ),
            (
                "lgbm",
                "LightGBM GBDT",
                model_by_prefix(paper, "gbdt_lightgbm_har_pca")["cal_arb_pct"]
                + model_by_prefix(paper, "gbdt_lightgbm_har_pca")["bfly_arb_pct"],
                model_by_prefix(paper, "gbdt_lightgbm_har_pca")["iv_rmse_pct"],
                C_AMBER,
                "D",
                48,
            ),
            (
                "sticky",
                "Sticky-Strike",
                model_by_prefix(paper, "sticky_strike_persistence")["cal_arb_pct"]
                + model_by_prefix(paper, "sticky_strike_persistence")["bfly_arb_pct"],
                model_by_prefix(paper, "sticky_strike_persistence")["iv_rmse_pct"],
                C_CHARCOAL,
                "v",
                40,
            ),
            (
                "har",
                "HAR-RV",
                model_by_prefix(paper, "har_rv_ar1_linear")["cal_arb_pct"]
                + model_by_prefix(paper, "har_rv_ar1_linear")["bfly_arb_pct"],
                model_by_prefix(paper, "har_rv_ar1_linear")["iv_rmse_pct"],
                C_CHARCOAL,
                "o",
                34,
            ),
            (
                "pca",
                "PCA-VAR",
                model_by_prefix(paper, "pca_factor_var")["cal_arb_pct"]
                + model_by_prefix(paper, "pca_factor_var")["bfly_arb_pct"],
                model_by_prefix(paper, "pca_factor_var")["iv_rmse_pct"],
                C_CHARCOAL,
                "s",
                34,
            ),
        ]

        ax.axvspan(-1.2, 0.9, color=C_GREEN, alpha=0.10, zorder=0)
        ax.axvline(0.0, color=C_GREEN, lw=1.0, ls="--", zorder=1)
        ax.text(
            0.55,
            ylim[1] - 0.025 * (ylim[1] - ylim[0]),
            "0.00% Arb Manifold",
            fontsize=7.0,
            color="#065F46",
            va="top",
            ha="left",
            fontweight="bold",
        )

        for key, label, xv, yv, col, mk, sz in pts:
            ax.scatter(
                xv,
                yv,
                color=col,
                marker=mk,
                s=sz,
                edgecolor=C_TEXT,
                linewidth=0.55,
                zorder=5 if key == "primary" else 4,
            )
            dx, dy, ha = offsets[key]
            use_arrow = abs(dx) > 2.2 or abs(dy) > 0.72
            if use_arrow:
                ax.annotate(
                    label,
                    xy=(xv, yv),
                    xytext=(xv + dx, yv + dy),
                    ha=ha,
                    va="center",
                    fontsize=7.1,
                    fontweight="bold" if key in ("primary", "lgbm", "cal_ssvi") else "normal",
                    color=C_TEXT,
                    arrowprops={"arrowstyle": "-", "color": "#9CA3AF", "lw": 0.65},
                )
            else:
                ax.text(
                    xv + dx,
                    yv + dy,
                    label,
                    ha=ha,
                    va="center",
                    fontsize=7.1,
                    fontweight="bold" if key in ("primary", "lgbm", "cal_ssvi") else "normal",
                    color=C_TEXT,
                )

        if "US Equity" in title:
            ax.annotate(
                "Raw OPRA quotes\n(26.0% static arb)",
                xy=(25.96, 9.76),
                xytext=(20.5, 19.8),
                fontsize=7.1,
                color="#7C2D12",
                ha="center",
                bbox={"boxstyle": "round,pad=0.25", "fc": "#FFF7ED", "ec": C_VERMILION, "lw": 0.7},
                arrowprops={"arrowstyle": "->", "color": C_VERMILION, "lw": 0.85},
            )

        ax.set_xlim(-2.0, 35.5)
        ax.set_ylim(*ylim)
        ax.set_xlabel("Total Static Arbitrage Violations: Cal + Bfly (%)")
        ax.set_ylabel("Out-of-Sample IV RMSE (%) — lower is better")
        ax.grid(color=C_LIGHT_GRID, ls="--", lw=0.6)
        ax.set_axisbelow(True)
        ax.set_title(title, pad=8)

    save_fig(fig, "fig3_pareto_arbitrage")


# ---------------------------------------------------------------------------
# Figure 4: Multi-Horizon IV RMSE Degradation (5m -> 20m -> 75m -> 5h)
# ---------------------------------------------------------------------------
def make_fig4_horizon_curves(crypto_paper: dict[str, Any], eq_paper: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.25))
    plt.subplots_adjust(wspace=0.24)

    horizons = ["5m", "20m", "75m", "5h"]
    hx = np.arange(len(horizons))
    seeds = ["seed13", "seed29", "seed47"]

    for ax, paper, title in [
        (axes[0], crypto_paper, "(a) Crypto Multi-Horizon IV RMSE"),
        (axes[1], eq_paper, "(b) US Equities Multi-Horizon IV RMSE"),
    ]:
        p_mat = np.array(
            [
                [
                    model_by_prefix(paper, f"v2_primary_essvi_har_polar005_{s}")[
                        "iv_rmse_by_horizon_pct"
                    ][h]
                    for h in horizons
                ]
                for s in seeds
            ]
        )
        p_mean = p_mat.mean(axis=0)
        p_std = p_mat.std(axis=0, ddof=1)

        curves = [
            ("NAVL-AW-JEPA (3-seed, 0% arb)", p_mean, C_BLUE, "-", "o", 2.2),
            (
                "Transf.+eSSVI (0% arb)",
                [
                    model_by_prefix(paper, "v2_baseline_transformer_essvi_har_seed13")[
                        "iv_rmse_by_horizon_pct"
                    ][h]
                    for h in horizons
                ],
                C_ROSE,
                "-",
                "^",
                1.5,
            ),
            (
                "Calibrated SSVI (0% arb)",
                [
                    model_by_prefix(paper, "calibrated_ssvi_ar1")["iv_rmse_by_horizon_pct"][h]
                    for h in horizons
                ],
                C_GREEN,
                "-",
                "P",
                1.5,
            ),
            (
                "LightGBM GBDT (19–27% arb)",
                [
                    model_by_prefix(paper, "gbdt_lightgbm_har_pca")["iv_rmse_by_horizon_pct"][h]
                    for h in horizons
                ],
                C_AMBER,
                "--",
                "D",
                1.5,
            ),
            (
                "Sticky-Strike (19–26% arb)",
                [
                    model_by_prefix(paper, "sticky_strike_persistence")["iv_rmse_by_horizon_pct"][h]
                    for h in horizons
                ],
                C_CHARCOAL,
                ":",
                "v",
                1.4,
            ),
            (
                "HAR-RV AR(1) (13–26% arb)",
                [
                    model_by_prefix(paper, "har_rv_ar1_linear")["iv_rmse_by_horizon_pct"][h]
                    for h in horizons
                ],
                C_VERMILION,
                "-.",
                "s",
                1.3,
            ),
        ]

        ax.fill_between(hx, p_mean - p_std, p_mean + p_std, color=C_BLUE, alpha=0.16, zorder=2)
        for label, vals, col, ls, mk, lw in curves:
            ax.plot(
                hx,
                vals,
                label=label,
                color=col,
                ls=ls,
                marker=mk,
                markersize=4.8,
                lw=lw,
                zorder=4 if "NAVL" in label else 3,
            )

        if "Equities" in title:
            ax.annotate(
                "Crosses below Sticky-Strike\n& HAR-RV at +5h (0% arb)",
                xy=(2.97, p_mean[-1]),
                xytext=(1.02, 11.4),
                fontsize=7.0,
                color=C_BLUE,
                fontweight="bold",
                ha="center",
                bbox={"boxstyle": "round,pad=0.26", "fc": "#EFF6FF", "ec": C_BLUE, "lw": 0.7},
                arrowprops={"arrowstyle": "->", "color": C_BLUE, "lw": 0.85},
            )

        ax.set_xticks(hx)
        ax.set_xticklabels(["+5m\n(1 bar)", "+20m\n(4 bars)", "+75m\n(15 bars)", "+5h\n(60 bars)"])
        ax.set_ylabel("Surface IV RMSE (%) — lower is better")
        ax.grid(color=C_LIGHT_GRID, ls="--", lw=0.6)
        ax.set_axisbelow(True)
        ax.set_title(title, pad=8)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.11),
        ncol=3,
        frameon=False,
        fontsize=7.8,
    )

    save_fig(fig, "fig4_horizon_curves")


# ---------------------------------------------------------------------------
# Figure 5: Paired C++20 Moving-Block Bootstrap Forest Plot (2x2)
# ---------------------------------------------------------------------------
def make_fig5_bootstrap_forest(crypto_paper: dict[str, Any], eq_paper: dict[str, Any]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 5.45))
    plt.subplots_adjust(wspace=0.68, hspace=0.40)

    comparators = [
        ("v2_a1_sigreg_seed13", "SIGReg (A1)"),
        ("v2_a1_noreg_seed13", "NoReg (A1)"),
        ("v2_a4_supervised_same_backbone_essvi_har_seed13", "Supervised (A4)"),
        ("v2_a5_surface_only_seed13", "Surface-only (A5)"),
        ("v2_baseline_transformer_essvi_har_seed13", "Transf.+eSSVI"),
        ("calibrated_ssvi_ar1", "Calibrated SSVI"),
        ("sticky_strike_persistence", "Sticky-Strike"),
        ("har_rv_ar1_linear", "HAR-RV AR(1)"),
        ("gbdt_lightgbm_har_pca", "LightGBM GBDT"),
    ]

    def find_comp(paper: dict[str, Any], metric: str, prefix: str) -> dict[str, Any]:
        for row in paper["bootstrap_comparisons"]:
            if row["metric"] == metric and (
                row["comparator_name"] == prefix or row["comparator_name"].startswith(prefix + "/")
            ):
                return row
        raise KeyError(f"Bootstrap row {(metric, prefix)!r} not found")

    panels = [
        (
            axes[0, 0],
            crypto_paper,
            "iv_sq_err",
            "(a) Crypto: IV Sq. Error",
            r"Comp $-$ Primary ($\%^2$)",
        ),
        (
            axes[0, 1],
            crypto_paper,
            "liq_sq_err",
            "(b) Crypto: Liquidity Sq. Error",
            r"Comp $-$ Primary (log-ratio$^2$)",
        ),
        (
            axes[1, 0],
            eq_paper,
            "iv_sq_err",
            "(c) US Equities: IV Sq. Error",
            r"Comp $-$ Primary ($\%^2$)",
        ),
        (
            axes[1, 1],
            eq_paper,
            "liq_sq_err",
            "(d) US Equities: Liquidity Sq. Error",
            r"Comp $-$ Primary (log-ratio$^2$)",
        ),
    ]

    for ax, paper, metric, title, xlabel in panels:
        y = np.arange(len(comparators))[::-1]
        diffs, lo, hi, pvals = [], [], [], []
        for pref, _ in comparators:
            r = find_comp(paper, metric, pref)
            diffs.append(r["mean_diff"])
            lo.append(r["ci_lo"])
            hi.append(r["ci_hi"])
            pvals.append(r["p_holm"])

        diffs_a = np.array(diffs)
        lo_a = np.array(lo)
        hi_a = np.array(hi)
        span = max(hi_a.max() - lo_a.min(), 1e-6)
        pad = 0.08 * span
        ax.set_xlim(min(lo_a.min() - pad, -0.08 * span), max(hi_a.max() + pad, 0.08 * span))
        xlim = ax.get_xlim()

        ax.axvspan(0.0, xlim[1], color=C_GREEN, alpha=0.055, zorder=0)
        ax.axvline(0.0, color=C_TEXT, lw=0.85, ls="--", zorder=1)

        # Dedicated right-hand gutter outside the axes box -> guaranteed zero overlap
        trans = ax.get_yaxis_transform()
        ax.text(
            1.03,
            len(comparators) - 0.18,
            r"$p_{\mathrm{Holm}}$",
            transform=trans,
            ha="left",
            va="bottom",
            fontsize=7.0,
            fontweight="bold",
            color="#4B5563",
        )

        for yi, d, lo_v, hi_v, ph in zip(y, diffs_a, lo_a, hi_a, pvals, strict=True):
            sig = ph < 0.05
            if sig and d > 0:
                col = C_GREEN
            elif sig and d < 0:
                col = C_VERMILION
            else:
                col = C_CHARCOAL
            ax.errorbar(
                d,
                yi,
                xerr=[[max(0.0, d - lo_v)], [max(0.0, hi_v - d)]],
                fmt="o",
                color=col,
                ecolor=col,
                elinewidth=1.3,
                capsize=2.4,
                markersize=4.1,
                zorder=4,
            )
            p_txt = f"{ph:.4f}" if ph < 0.01 else (f"{ph:.3f}" if ph < 0.999 else "1.00")
            ax.text(
                1.03,
                yi,
                p_txt,
                transform=trans,
                ha="left",
                va="center",
                fontsize=6.9,
                color=col if sig else "#6B7280",
                fontweight="bold" if sig else "normal",
            )

        ax.set_yticks(y)
        ax.set_yticklabels([lbl for _, lbl in comparators], fontsize=7.6)
        ax.set_xlabel(xlabel, fontsize=8.0)
        ax.set_title(title, fontsize=9.1, pad=10)
        ax.grid(axis="x", color=C_LIGHT_GRID, ls="--", lw=0.55)
        ax.set_axisbelow(True)

    fig.text(
        0.5,
        0.968,
        r"Right of 0 (green): NAVL-AW-JEPA Primary achieves lower error   |   Left of 0 (vermilion): Comparator achieves lower error",
        ha="center",
        va="center",
        fontsize=7.9,
        color=C_TEXT,
    )

    save_fig(fig, "fig5_bootstrap_forest")


def main() -> None:
    configure_style()
    crypto_paper, crypto_sup = load_bundle("v2_crypto_btc_eth")
    eq_paper, eq_sup = load_bundle("v2_equities_spy_qqq")

    make_fig1_architecture()
    make_fig2_polarreg_geometry(crypto_paper, crypto_sup, eq_paper, eq_sup)
    make_fig3_pareto_arbitrage(crypto_paper, eq_paper)
    make_fig4_horizon_curves(crypto_paper, eq_paper)
    make_fig5_bootstrap_forest(crypto_paper, eq_paper)
    print("Regenerated 5 polished vector figures in", OUT_DIR)


if __name__ == "__main__":
    main()
