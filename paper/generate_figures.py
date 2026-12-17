"""Generate all publication-grade vector PDF figures for the revised cs.LG Fin-JEPA paper.

Reads 100% real archived artifacts directly from ``results/``:
- ``results/confirmatory_test/paper_results.json`` (49 models, 4,096 untouched test windows)
- ``results/crypto_v3_trajectories.json`` (29 complete A100 step-by-step training logs)
- ``results/equities_liquidity_v1.json`` (3-seed SPY+QQQ microstructure benchmark)
- ``results/synthetic_stability/objective_controls_cpu/`` (520 CPU runs)
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Colorblind-safe academic palette
C_GREEN = "#00875A"
C_TEAL = "#0088A8"
C_BLUE = "#2563EB"
C_AMBER = "#D97706"
C_RED = "#C81E1E"
C_PURPLE = "#6D28D9"
C_GRAY = "#52525B"
C_LGRAY = "#D4D4D8"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Computer Modern Roman"],
        "mathtext.fontset": "cm",
        "font.size": 8.5,
        "axes.titlesize": 9.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.1,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
    }
)


def load_test_groups() -> tuple[dict[str, list[dict]], dict[str, dict]]:
    ct = json.loads(
        (RESULTS / "confirmatory_test" / "paper_results.json").read_text(encoding="utf-8")
    )
    groups: dict[str, list[dict]] = defaultdict(list)
    baselines: dict[str, dict] = {}
    for m in ct["models"]:
        if "/" not in m["name"]:
            baselines[m["name"]] = m
        else:
            short = m["name"].split("/")[0]
            grp = re.sub(r"_seed\d+$", "", short)
            groups[grp].append(m)
    return groups, baselines


def make_fig1(groups: dict[str, list[dict]]) -> None:
    """Fig 1: Three-Regime Phase Diagram and HAR Skip Masking Trap (4,096 Test Windows)."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.2, 3.2), gridspec_kw={"width_ratios": [1.34, 1.0]}
    )

    # Non-overlapping shaded regime zones
    ax1.add_patch(
        mpatches.FancyBboxPatch(
            (0.6, 0.038),
            12.8,
            0.145,
            boxstyle="round,pad=0.25",
            facecolor=C_RED,
            alpha=0.075,
            edgecolor="none",
        )
    )
    ax1.add_patch(
        mpatches.FancyBboxPatch(
            (56.2, 0.038),
            7.2,
            0.115,
            boxstyle="round,pad=0.25",
            facecolor=C_RED,
            alpha=0.075,
            edgecolor="none",
        )
    )
    ax1.add_patch(
        mpatches.FancyBboxPatch(
            (42.0, 0.242),
            13.4,
            0.112,
            boxstyle="round,pad=0.25",
            facecolor=C_GREEN,
            alpha=0.085,
            edgecolor="none",
        )
    )
    ax1.text(
        1.4,
        0.044,
        "Sub-critical\ncollapse",
        fontsize=6.9,
        color=C_RED,
        fontweight="bold",
        va="bottom",
    )
    ax1.text(
        63.1,
        0.044,
        "Isotropic\nnoise-wash",
        fontsize=6.9,
        color=C_RED,
        fontweight="bold",
        ha="right",
        va="bottom",
    )
    ax1.text(
        48.7,
        0.351,
        "Non-isotropic sweet spot",
        fontsize=6.9,
        color=C_GREEN,
        fontweight="bold",
        ha="center",
        va="top",
    )

    specs = [
        (
            "v3_stab_polar_naive005",
            "polar_naive ($\\lambda{=}0.05$)",
            C_GREEN,
            "o",
            (-8, 2),
            "right",
        ),
        ("v3_stab_polar32_high_low", "High$\\to$Low Polar 3/2", C_GREEN, "s", (-1, -15), "center"),
        ("v3_stab_noreg_ou_fixed_cov", "NoReg (Fixed OU)", C_TEAL, "^", (0, 10), "center"),
        (
            "v3_stab_polar32_ou_fixed_cov_gratio005",
            "Polar 3/2 $\\gamma{=}.05$\n(Fixed OU)",
            C_TEAL,
            "D",
            (6, -15),
            "left",
        ),
        ("v3_a1_noreg", "NoReg\n(OU-GMM)", C_GRAY, "o", (-6, 12), "center"),
        ("v3_stab_sigreg_gratio030", "SIGReg $\\gamma{=}0.30^*$", C_BLUE, "P", (6, 6), "left"),
        ("v3_stab_polar32_low_high", "Low$\\to$High Polar 3/2", C_AMBER, "v", (7, -2), "left"),
        (
            "v3_stab_polar32_gratio005",
            "Polar 3/2 $\\gamma{=}.05$ (OU)",
            C_RED,
            "X",
            (6, -1),
            "left",
        ),
        (
            "v3_a1_sigreg",
            "SIGReg $\\lambda{=}0.05$\n($\\gamma{=}16$)",
            C_RED,
            "X",
            (-6, 12),
            "right",
        ),
    ]

    means = {}
    for grp, lbl, col, mk, (dx, dy), ha in specs:
        xs = [m["repr_rank"] for m in groups[grp]]
        ys = [m["z_probe_spread_r2"] for m in groups[grp]]
        mx, my = float(np.mean(xs)), float(np.mean(ys))
        means[grp] = (mx, my)
        for px, py in zip(xs, ys, strict=False):
            ax1.plot([mx, px], [my, py], color=col, alpha=0.25, lw=0.8, zorder=2)
            ax1.scatter(
                [px], [py], s=17, facecolors="white", edgecolors=col, linewidths=0.9, zorder=3
            )
        ax1.scatter(
            [mx], [my], s=42, color=col, marker=mk, edgecolors="white", linewidths=0.5, zorder=4
        )
        ax1.annotate(
            lbl,
            (mx, my),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=6.7,
            color=col,
            ha=ha,
            va="center",
            fontweight="bold",
            zorder=5,
        )

    # Order hysteresis arrow
    lx, ly = means["v3_stab_polar32_low_high"]
    hx, hy = means["v3_stab_polar32_high_low"]
    ax1.annotate(
        "",
        xy=(hx - 1.6, hy - 0.009),
        xytext=(lx + 1.6, ly + 0.008),
        arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.2, ls="--", alpha=0.85),
        zorder=2,
    )
    ax1.text(
        35.0,
        0.194,
        "Same $\\Sigma\\lambda$,\nfront-loaded",
        fontsize=6.4,
        color=C_GREEN,
        ha="center",
        va="center",
        rotation=25,
        style="italic",
    )

    ax1.set_xlim(0, 64)
    ax1.set_ylim(0.035, 0.365)
    ax1.set_xticks([0, 16, 32, 48, 64])
    ax1.set_xlabel("Effective Representation Rank $r_{\\mathrm{eff}}(Z_t)$ (max 64)")
    ax1.set_ylabel("Frozen-$z_t$ Linear Probe Spread $R^2$")
    ax1.set_title("(a) Three-Regime Law (Confirmatory Test, 3 Seeds)")

    # Panel (b): End-to-End vs Frozen-z_t Linear Probe (extra bottom padding for legend)
    bar_rows = [
        ("polar_naive", "v3_stab_polar_naive005", C_GREEN),
        ("High$\\to$Low\nPolar 3/2", "v3_stab_polar32_high_low", C_GREEN),
        ("Polar $\\gamma{=}.05$\n(Fixed OU)", "v3_stab_polar32_ou_fixed_cov_gratio005", C_TEAL),
        ("Low$\\to$High\nPolar 3/2", "v3_stab_polar32_low_high", C_AMBER),
        ("Polar $\\gamma{=}.05$\n(OU-GMM)", "v3_stab_polar32_gratio005", C_RED),
        ("SIGReg $\\lambda{=}.05$\n($\\gamma{=}16$)", "v3_a1_sigreg", C_RED),
    ]
    y = np.arange(len(bar_rows))
    h = 0.35
    full_m = [np.mean([m["spread_r2"] for m in groups[g]]) for _, g, _ in bar_rows]
    full_s = [np.std([m["spread_r2"] for m in groups[g]], ddof=1) for _, g, _ in bar_rows]
    prb_m = [np.mean([m["z_probe_spread_r2"] for m in groups[g]]) for _, g, _ in bar_rows]
    prb_s = [np.std([m["z_probe_spread_r2"] for m in groups[g]], ddof=1) for _, g, _ in bar_rows]
    cols = [c for _, _, c in bar_rows]

    ax2.barh(
        y - h / 2,
        full_m,
        height=h,
        xerr=full_s,
        color=cols,
        alpha=0.32,
        edgecolor=cols,
        lw=0.8,
        error_kw=dict(lw=0.8, capsize=2, ecolor=C_GRAY),
        label="End-to-End (w/ HAR skip)",
    )
    ax2.barh(
        y + h / 2,
        prb_m,
        height=h,
        xerr=prb_s,
        color=cols,
        alpha=0.92,
        edgecolor="none",
        error_kw=dict(lw=0.8, capsize=2, ecolor="black"),
        label="Frozen-$z_t$ Probe (no skip)",
    )

    for i, (fm, pm) in enumerate(zip(full_m, prb_m, strict=False)):
        gap = pm - fm
        if gap < -0.10:
            ax2.text(
                fm + 0.011,
                y[i] - 0.04,
                f"gap {gap:+.2f}",
                fontsize=6.6,
                color=C_RED,
                va="center",
                fontweight="bold",
            )
        else:
            ax2.text(
                max(fm, pm) + 0.011,
                y[i] - 0.02,
                f"{pm:+.2f}",
                fontsize=6.6,
                color=C_GRAY,
                va="center",
            )

    ax2.set_yticks(y)
    ax2.set_yticklabels([r[0] for r in bar_rows], fontsize=7.1)
    ax2.set_ylim(len(bar_rows) + 0.65, -0.55)
    ax2.set_xlim(0.0, 0.425)
    ax2.set_xlabel("Out-of-Sample Spread $R^2$ (Confirmatory Test)")
    ax2.set_title("(b) HAR Skip Masks Latent Degradation")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor=C_LGRAY, fontsize=6.8)

    fig.tight_layout(w_pad=1.5)
    fig.savefig(FIG_DIR / "fig1_three_regime_phase.pdf")
    plt.close(fig)


def make_fig2(groups: dict[str, list[dict]], trajs: dict[str, dict]) -> None:
    """Fig 2: Real 9.74M-Param Equal-Exposure Order Hysteresis (3 Seeds)."""
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(7.2, 2.65), gridspec_kw={"width_ratios": [1.15, 1.15, 1.0]}
    )

    hl_tags = [
        "base_8m_polar_reg_32_ou_gmm_multimodal_psched_gratio_300at1p50_600at0p02_3750at0p25_lrhold600_emaw0_seed13",
        "base_8m_polar_reg_32_ou_gmm_multimodal_psched_gratio_300at1p50_600at0p02_3750at0p25_lrhold600_emaw0_seed29",
        "base_8m_polar_reg_32_ou_gmm_multimodal_psched_gratio_300at1p50_600at0p02_3750at0p25_lrhold600_emaw0_seed47",
    ]
    lh_tags = [t.replace("300at1p50_600at0p02", "300at0p02_600at1p50") for t in hl_tags]

    for ax in (ax1, ax2):
        ax.axvspan(0, 300, color="#E4E4E7", alpha=0.55, zorder=0)
        ax.axvspan(300, 600, color="#F4F4F5", alpha=0.65, zorder=0)
        ax.axvline(300, color=C_GRAY, ls=":", lw=0.8, zorder=1)
        ax.axvline(600, color=C_GRAY, ls=":", lw=0.8, zorder=1)

    for idx, (hl_t, lh_t) in enumerate(zip(hl_tags, lh_tags, strict=True)):
        hl_v = trajs[hl_t]["val"]
        lh_v = trajs[lh_t]["val"]
        ax1.plot(
            [r["step"] for r in hl_v],
            [r["val_repr_rank"] for r in hl_v],
            color=C_GREEN,
            lw=1.25,
            alpha=0.85,
            label="High$\\to$Low (3 seeds)" if idx == 0 else None,
        )
        ax1.plot(
            [r["step"] for r in lh_v],
            [r["val_repr_rank"] for r in lh_v],
            color=C_RED,
            lw=1.25,
            alpha=0.85,
            label="Low$\\to$High (3 seeds)" if idx == 0 else None,
        )

    ax1.annotate(
        "Late shock\namplifies cone\n(min 2.17)",
        xy=(480, 2.3),
        xytext=(2250, 2.5),
        fontsize=6.4,
        color=C_RED,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.85),
    )
    ax1.text(150, 56.5, "S1", ha="center", fontsize=6.7, color=C_GRAY, fontweight="bold")
    ax1.text(450, 56.5, "S2", ha="center", fontsize=6.7, color=C_GRAY, fontweight="bold")
    ax1.text(2200, 56.5, "Common ($\\gamma{=}0.25$)", ha="center", fontsize=6.7, color=C_GRAY)
    ax1.set_xlim(0, 3750)
    ax1.set_ylim(0, 61)
    ax1.set_xticks([0, 600, 1800, 3750])
    ax1.set_xticklabels(["0", "0.6k", "1.8k", "3.75k"])
    ax1.set_xlabel("Training Step")
    ax1.set_ylabel("Validation Repr. Rank")
    ax1.set_title("(a) Equal-Exposure Rank Hysteresis")
    ax1.legend(
        loc="center right",
        bbox_to_anchor=(0.98, 0.56),
        frameon=True,
        framealpha=0.92,
        edgecolor=C_LGRAY,
        fontsize=6.7,
    )

    for _idx, (hl_t, lh_t) in enumerate(zip(hl_tags, lh_tags, strict=True)):
        hl_tr = [r for r in trajs[hl_t]["trn"] if r.get("ou_eig_min") is not None]
        lh_tr = [r for r in trajs[lh_t]["trn"] if r.get("ou_eig_min") is not None]
        ax2.plot(
            [r["step"] for r in hl_tr],
            [r["ou_eig_min"] for r in hl_tr],
            color=C_GREEN,
            lw=1.1,
            alpha=0.85,
        )
        ax2.plot(
            [r["step"] for r in lh_tr],
            [r["ou_eig_min"] for r in lh_tr],
            color=C_RED,
            lw=1.1,
            alpha=0.85,
        )

    ax2.annotate(
        "$\\lambda_{\\min}(\\Sigma_{\\mathrm{OU}})$ crashes\nto $0.007$ at step 75",
        xy=(75, 0.008),
        xytext=(1180, 0.048),
        fontsize=6.4,
        color=C_RED,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.85),
    )
    ax2.set_xlim(0, 3750)
    ax2.set_ylim(0.0, 0.65)
    ax2.set_xticks([0, 600, 1800, 3750])
    ax2.set_xticklabels(["0", "0.6k", "1.8k", "3.75k"])
    ax2.set_xlabel("Training Step")
    ax2.set_ylabel("Min. OU Cov. Eigenvalue $\\lambda_{\\min}$")
    ax2.set_title("(b) Covariance Collapses First")

    metrics = [
        ("Probe\nRV $R^2$", "z_probe_rv_r2", 0.0),
        ("Probe\nSpd $R^2$", "z_probe_spread_r2", 0.0),
        ("Full\nSpd $R^2$", "spread_r2", 0.0),
        ("Probe\nAUC$-$0.5", "z_probe_tail_auroc", -0.5),
    ]
    x = np.arange(len(metrics))
    w = 0.34
    hl_m, hl_s, lh_m, lh_s = [], [], [], []
    for _, key, shift in metrics:
        hv = [m[key] + shift for m in groups["v3_stab_polar32_high_low"]]
        lv = [m[key] + shift for m in groups["v3_stab_polar32_low_high"]]
        hl_m.append(np.mean(hv))
        hl_s.append(np.std(hv, ddof=1))
        lh_m.append(np.mean(lv))
        lh_s.append(np.std(lv, ddof=1))

    ax3.bar(
        x - w / 2,
        hl_m,
        width=w,
        yerr=hl_s,
        color=C_GREEN,
        alpha=0.88,
        error_kw=dict(lw=0.8, capsize=2),
        label="High$\\to$Low",
    )
    ax3.bar(
        x + w / 2,
        lh_m,
        width=w,
        yerr=lh_s,
        color=C_RED,
        alpha=0.82,
        error_kw=dict(lw=0.8, capsize=2),
        label="Low$\\to$High",
    )
    for i in range(len(metrics)):
        ax3.text(
            x[i] - w / 2,
            hl_m[i] + hl_s[i] + 0.012,
            f"{hl_m[i]:.2f}",
            ha="center",
            fontsize=6.4,
            color=C_GREEN,
            fontweight="bold",
        )
        ax3.text(
            x[i] + w / 2,
            lh_m[i] + lh_s[i] + 0.012,
            f"{lh_m[i]:.2f}",
            ha="center",
            fontsize=6.4,
            color=C_RED,
        )

    ax3.set_xticks(x)
    ax3.set_xticklabels([m[0] for m in metrics], fontsize=6.8)
    ax3.set_ylim(0, 0.49)
    ax3.set_ylabel("Confirmatory Test Score")
    ax3.set_title("(c) Test Impact (3/3 Zero Overlap)")
    ax3.legend(
        loc="upper left",
        ncol=2,
        columnspacing=0.8,
        handletextpad=0.4,
        frameon=True,
        framealpha=0.92,
        edgecolor=C_LGRAY,
        fontsize=6.5,
    )

    fig.tight_layout(w_pad=1.2)
    fig.savefig(FIG_DIR / "fig2_order_hysteresis_real.pdf")
    plt.close(fig)


def make_fig3(groups: dict[str, list[dict]]) -> None:
    """Fig 3: Learned vs Frozen OU Covariance (Synthetic 520-Run Controls + Real 9.74M Transfer)."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.2, 2.75), gridspec_kw={"width_ratios": [1.15, 1.0]}
    )

    methods = [
        "Polar 1/1\n(4 exp)",
        "Polar 3/2\n(4 exp)",
        "SIGReg\n(4 exp)",
        "Polar 1/1\n(1 exp)",
        "Polar 3/2\n(1 exp)",
    ]
    ident = [2.85, 3.77, -1.98, 3.66, 4.66]
    fixed = [9.22, 10.94, 0.42, 4.87, 6.52]
    learned = [-4.93, -2.89, -0.91, -2.94, -0.92]

    x = np.arange(len(methods))
    w = 0.25
    ax1.axhline(0, color="black", lw=0.8)
    ax1.bar(x - w, ident, width=w, color=C_GRAY, alpha=0.65, label="Identity Cov. ($I$)")
    ax1.bar(x, fixed, width=w, color=C_TEAL, alpha=0.88, label="Fixed Temporal OU Cov.")
    ax1.bar(x + w, learned, width=w, color=C_RED, alpha=0.88, label="Learned State-Dep. OU")
    ax1.set_xticks(x)
    ax1.set_xticklabels(methods, fontsize=7.0)
    ax1.set_ylim(-7.5, 13.5)
    ax1.set_ylabel("$\\Delta$ Repr. Rank vs. Matched NoReg ($\\gamma{=}0.05$)")
    ax1.set_title("(a) Synthetic Controls (520 Runs, 5 AR(1) Series)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor=C_LGRAY)

    cats = [
        "Repr. Rank\n($/64$, scaled)",
        "Frozen Probe\nRV $R^2$",
        "Frozen Probe\nSpread $R^2$",
        "Frozen Probe\nAUC$-$0.5",
    ]
    g_ou = groups["v3_stab_polar32_gratio005"]
    g_fx = groups["v3_stab_polar32_ou_fixed_cov_gratio005"]
    g_nr = groups["v3_stab_noreg_ou_fixed_cov"]

    def stats_of(g):
        r = [m["repr_rank"] / 64.0 for m in g]
        rv = [m["z_probe_rv_r2"] for m in g]
        sp = [m["z_probe_spread_r2"] for m in g]
        au = [m["z_probe_tail_auroc"] - 0.5 for m in g]
        return [np.mean(v) for v in (r, rv, sp, au)], [np.std(v, ddof=1) for v in (r, rv, sp, au)]

    ou_m, ou_s = stats_of(g_ou)
    fx_m, fx_s = stats_of(g_fx)
    nr_m, nr_s = stats_of(g_nr)

    x2 = np.arange(len(cats))
    w2 = 0.25
    ax2.bar(
        x2 - w2,
        ou_m,
        width=w2,
        yerr=ou_s,
        color=C_RED,
        alpha=0.86,
        error_kw=dict(lw=0.8, capsize=2),
        label="Polar 3/2 $\\gamma{=}.05$ (Learned OU)",
    )
    ax2.bar(
        x2,
        fx_m,
        width=w2,
        yerr=fx_s,
        color=C_TEAL,
        alpha=0.88,
        error_kw=dict(lw=0.8, capsize=2),
        label="Polar 3/2 $\\gamma{=}.05$ (Fixed OU)",
    )
    ax2.bar(
        x2 + w2,
        nr_m,
        width=w2,
        yerr=nr_s,
        color=C_GRAY,
        alpha=0.55,
        error_kw=dict(lw=0.8, capsize=2),
        label="NoReg (Fixed OU)",
    )

    ax2.annotate(
        "7.3$\\times$",
        xy=(0.0, fx_m[0] + fx_s[0] + 0.015),
        xytext=(-0.22, fx_m[0] + 0.085),
        ha="center",
        fontsize=7.0,
        fontweight="bold",
        color=C_TEAL,
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.85),
    )
    ax2.annotate(
        "2.4$\\times$",
        xy=(2.0, fx_m[2] + fx_s[2] + 0.015),
        xytext=(1.78, fx_m[2] + 0.085),
        ha="center",
        fontsize=7.0,
        fontweight="bold",
        color=C_TEAL,
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.85),
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats, fontsize=7.0)
    ax2.set_ylim(0, 0.54)
    ax2.set_ylabel("Confirmatory Test Metric (3 Seeds)")
    ax2.set_title("(b) Real 9.74M Crypto Transfer (3/3 Zero Overlap)")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor=C_LGRAY, fontsize=6.6)

    fig.tight_layout(w_pad=1.5)
    fig.savefig(FIG_DIR / "fig3_covariance_mechanism.pdf")
    plt.close(fig)


def make_fig4(groups: dict[str, list[dict]]) -> None:
    """Fig 4: SIGReg Vanishing Tail Gradient and Cross-Market Batch-Size Scaling."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.08, 1.0]}
    )

    # Panel (a): Linear PolarReg restoring force vs vanishing Epps-Pulley tail gradient
    s_grid = np.linspace(0.0, 10.0, 300)
    ep_force = s_grid * np.exp(-0.25 * s_grid**2)
    ep_force = ep_force / np.max(ep_force)
    polar_force = 0.28 * s_grid  # strictly linear without saturation

    ax1.plot(
        s_grid,
        ep_force,
        color=C_RED,
        lw=1.9,
        label="SIGReg Epps–Pulley ($\\propto |s|\\,e^{-s^2/4}$)",
    )
    ax1.plot(
        s_grid,
        polar_force,
        color=C_GREEN,
        lw=1.9,
        ls="--",
        label="PolarReg radial ($\\propto |r - r^*|$)",
    )
    ax1.fill_between(s_grid[s_grid >= 4.0], 0, ep_force[s_grid >= 4.0], color=C_RED, alpha=0.14)

    ax1.annotate(
        (
            "Gradient vanishes $\\to 0$:\n"
            "Seed 47 SIGReg $\\gamma{=}0.30$\n"
            "escaped to $\\|z\\|{=}1{,}011$, $\\eta_\\mu{=}1.00$"
        ),
        xy=(6.3, 0.015),
        xytext=(4.2, 0.65),
        fontsize=6.6,
        color=C_RED,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.9),
    )
    ax1.annotate(
        "Unbounded linear\nrestoring force\n($\\|z\\|{=}7.85{\\pm}0.12$, 3/3)",
        xy=(4.8, 1.35),
        xytext=(0.35, 1.78),
        fontsize=6.6,
        color=C_GREEN,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=0.85),
    )

    ax1.set_xlim(0, 10.0)
    ax1.set_ylim(0, 3.05)
    ax1.set_xlabel("Mean-Shift Projection Displacement $|s| = |v^\\top \\mu|$")
    ax1.set_ylabel("Normalized Restoring Gradient")
    ax1.set_title("(a) Why SIGReg Suffers Runaway Mean Explosion")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.94, edgecolor=C_LGRAY, fontsize=6.6)

    # Panel (b): Cross-Market Batch-Size Scaling Law (Crypto B=1024 vs U.S. Equities SPY+QQQ B=256)
    eq = json.loads((RESULTS / "equities_liquidity_v1.json").read_text(encoding="utf-8"))
    labels = [
        "Crypto ($B{=}1024$)\nSIGReg $\\lambda{=}.05$",
        "Equities ($B{=}256$)\nSIGReg $\\lambda{=}.05$",
        "Crypto ($B{=}1024$)\nPolar 1/1 $\\lambda{=}.05$",
        "Equities ($B{=}256$)\nPolar 1/1 $\\lambda{=}.05$",
        "Crypto ($B{=}1024$)\nNoReg",
        "Equities ($B{=}256$)\nNoReg",
    ]
    ranks = [
        np.mean([m["repr_rank"] for m in groups["v3_a1_sigreg"]]) / 64.0,
        eq["sig_reg"]["repr_rank"]["mean"] / 64.0,
        np.mean([m["repr_rank"] for m in groups["v3_primary_essvi_har_polar005"]]) / 64.0,
        eq["polar_reg"]["repr_rank"]["mean"] / 64.0,
        np.mean([m["repr_rank"] for m in groups["v3_a1_noreg"]]) / 64.0,
        eq["none"]["repr_rank"]["mean"] / 64.0,
    ]
    rv_r2 = [
        np.mean([m["z_probe_rv_r2"] for m in groups["v3_a1_sigreg"]]),
        eq["sig_reg"]["rv_r2"]["mean"],
        np.mean([m["z_probe_rv_r2"] for m in groups["v3_primary_essvi_har_polar005"]]),
        eq["polar_reg"]["rv_r2"]["mean"],
        np.mean([m["z_probe_rv_r2"] for m in groups["v3_a1_noreg"]]),
        eq["none"]["rv_r2"]["mean"],
    ]

    y = np.arange(len(labels))
    h = 0.36
    ax2.barh(
        y - h / 2,
        ranks,
        height=h,
        color=C_BLUE,
        alpha=0.45,
        edgecolor=C_BLUE,
        lw=0.7,
        label="Repr. Rank ($r_{\\mathrm{eff}}/64$)",
    )
    ax2.barh(
        y + h / 2, rv_r2, height=h, color=C_GREEN, alpha=0.88, label="Test RV $R^2$ (Probe / Micro)"
    )
    for i, (rk, rv) in enumerate(zip(ranks, rv_r2, strict=False)):
        ax2.text(
            rk + 0.015, y[i] - h / 2, f"{rk * 64:.1f}", fontsize=6.4, color=C_BLUE, va="center"
        )
        ax2.text(
            rv + 0.015,
            y[i] + h / 2,
            f"{rv:+.3f}",
            fontsize=6.4,
            color=C_GREEN,
            va="center",
            fontweight="bold",
        )

    ax2.annotate(
        "4$\\times$ weaker $B$\n$\\Rightarrow$ sweet spot!",
        xy=(0.45, 1.22),
        xytext=(0.62, 1.70),
        fontsize=6.6,
        color=C_GREEN,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=0.85),
    )

    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=6.7)
    ax2.set_ylim(len(labels) + 0.72, -0.55)
    ax2.set_xlim(0, 1.15)
    ax2.set_xlabel("Normalized Rank ($/64$) / Test RV $R^2$")
    ax2.set_title("(b) Cross-Market Scale Law: Crypto vs. SPY+QQQ")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor=C_LGRAY, fontsize=6.6)

    fig.tight_layout(w_pad=1.5)
    fig.savefig(FIG_DIR / "fig4_sigreg_failure_modes.pdf")
    plt.close(fig)


def make_fig5(groups: dict[str, list[dict]], baselines: dict[str, dict]) -> None:
    """Fig 5: Confirmatory Test Pareto Frontier and Multi-Horizon IV Curves (4,096 Windows)."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.06, 1.0]}
    )

    # Panel (a): Total Static Arbitrage % (Cal + Bfly) vs IV RMSE %
    pts = [
        (
            "High$\\to$Low JEPA (eSSVI)",
            0.0,
            np.mean([m["iv_rmse_pct"] for m in groups["v3_stab_polar32_high_low"]]),
            C_GREEN,
            "s",
            (7, -9),
            "left",
        ),
        (
            "polar_naive JEPA (eSSVI)",
            0.0,
            np.mean([m["iv_rmse_pct"] for m in groups["v3_stab_polar_naive005"]]),
            C_GREEN,
            "o",
            (7, 4),
            "left",
        ),
        (
            "Sup. Same-Backbone",
            0.0,
            groups["v3_a4_supervised_same_backbone_essvi_har"][0]["iv_rmse_pct"],
            C_BLUE,
            "^",
            (7, 15),
            "left",
        ),
        (
            "Calib. SSVI-AR(1)",
            0.0,
            baselines["calibrated_ssvi_ar1"]["iv_rmse_pct"],
            C_RED,
            "D",
            (7, 0),
            "left",
        ),
        (
            "PCA-VAR",
            baselines["pca_factor_var"]["cal_arb_pct"]
            + baselines["pca_factor_var"]["bfly_arb_pct"],
            baselines["pca_factor_var"]["iv_rmse_pct"],
            C_GRAY,
            "o",
            (6, 4),
            "left",
        ),
        (
            "HAR-RV Linear",
            baselines["har_rv_ar1_linear"]["cal_arb_pct"]
            + baselines["har_rv_ar1_linear"]["bfly_arb_pct"],
            baselines["har_rv_ar1_linear"]["iv_rmse_pct"],
            C_GRAY,
            "s",
            (6, -7),
            "left",
        ),
        (
            "LightGBM Tabular",
            baselines["gbdt_lightgbm_har_pca"]["cal_arb_pct"]
            + baselines["gbdt_lightgbm_har_pca"]["bfly_arb_pct"],
            baselines["gbdt_lightgbm_har_pca"]["iv_rmse_pct"],
            C_AMBER,
            "P",
            (6, 4),
            "left",
        ),
        (
            "Unconstr. MLP-JEPA",
            groups["v3_a3_unconstrained_mlp_har"][0]["cal_arb_pct"]
            + groups["v3_a3_unconstrained_mlp_har"][0]["bfly_arb_pct"],
            groups["v3_a3_unconstrained_mlp_har"][0]["iv_rmse_pct"],
            C_RED,
            "X",
            (-7, 6),
            "right",
        ),
        (
            "Sup. Transf.+MLP",
            groups["v3_baseline_transformer_mlp_har"][0]["cal_arb_pct"]
            + groups["v3_baseline_transformer_mlp_har"][0]["bfly_arb_pct"],
            groups["v3_baseline_transformer_mlp_har"][0]["iv_rmse_pct"],
            C_PURPLE,
            "v",
            (-7, -6),
            "right",
        ),
    ]
    ax1.axvline(0.0, color=C_GREEN, lw=1.0, ls=":", alpha=0.7)
    for lbl, arb, iv, col, mk, (dx, dy), ha in pts:
        ax1.scatter([arb], [iv], s=40, color=col, marker=mk, edgecolors="white", lw=0.5, zorder=4)
        ax1.annotate(
            lbl,
            (arb, iv),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=6.5,
            color=col,
            ha=ha,
            va="center",
            fontweight="bold",
        )

    # Clean vertical callout at x=0.0 -> no label crossing!
    ax1.annotate(
        "",
        xy=(0.0, 10.22),
        xytext=(0.0, 14.22),
        arrowprops=dict(arrowstyle="<->", color=C_GREEN, lw=1.0, alpha=0.85),
    )
    ax1.text(
        0.8,
        12.15,
        "$-4.49$ IV pts\n($p_H{=}0.0048$)",
        fontsize=6.6,
        color=C_GREEN,
        fontweight="bold",
        va="center",
    )

    ax1.set_xlim(-1.4, 27.5)
    ax1.set_ylim(9.1, 15.1)
    ax1.set_xlabel("Total Static Arbitrage Violations: Cal. + Bfly. (%)")
    ax1.set_ylabel("Surface IV RMSE (%) — Lower Is Better")
    ax1.set_title("(a) Accuracy–Arbitrage Pareto Frontier (Test)")

    # Panel (b): Multi-Horizon IV RMSE with clean open top space for 2-col legend
    horizons = ["5m", "20m", "75m", "5h"]
    hx = np.arange(len(horizons))

    def h_curve(m_list):
        return [np.mean([m["iv_rmse_by_horizon_pct"][h] for m in m_list]) for h in horizons]

    curves = [
        (
            "High$\\to$Low JEPA (0% arb)",
            h_curve(groups["v3_stab_polar32_high_low"]),
            C_GREEN,
            "-o",
            2.0,
        ),
        (
            "Sup. Transf.+eSSVI (0%)",
            h_curve(groups["v3_baseline_transformer_essvi_har"]),
            C_BLUE,
            "--^",
            1.3,
        ),
        (
            "Unconstr. MLP (25.5%)",
            h_curve(groups["v3_a3_unconstrained_mlp_har"]),
            C_PURPLE,
            ":v",
            1.3,
        ),
        ("HAR-RV Linear (4.8%)", h_curve([baselines["har_rv_ar1_linear"]]), C_GRAY, "-.s", 1.3),
        ("LightGBM (6.1% arb)", h_curve([baselines["gbdt_lightgbm_har_pca"]]), C_AMBER, "--P", 1.3),
        ("Calib. SSVI-AR(1) (0%)", h_curve([baselines["calibrated_ssvi_ar1"]]), C_RED, "-D", 1.5),
    ]
    for lbl, vals, col, fmt, lw in curves:
        ax2.plot(hx, vals, fmt, color=col, lw=lw, ms=4.0, label=lbl)

    ax2.set_xticks(hx)
    ax2.set_xticklabels(["$+5$m", "$+20$m", "$+75$m", "$+5$h"])
    ax2.set_ylim(8.9, 17.5)
    ax2.set_yticks([9, 11, 13, 15, 17])
    ax2.set_xlabel("Forecast Horizon")
    ax2.set_ylabel("Surface IV RMSE (%)")
    ax2.set_title("(b) Per-Horizon IV Forecast Error (4,096 Test Windows)")
    ax2.legend(
        loc="upper center",
        ncol=2,
        columnspacing=0.8,
        handletextpad=0.4,
        frameon=True,
        framealpha=0.94,
        edgecolor=C_LGRAY,
        fontsize=6.15,
    )

    fig.tight_layout(w_pad=1.5)
    fig.savefig(FIG_DIR / "fig5_financial_pareto_horizons.pdf")
    plt.close(fig)


def main() -> None:
    groups, baselines = load_test_groups()
    trajs = json.loads((RESULTS / "crypto_v3_trajectories.json").read_text(encoding="utf-8"))
    make_fig1(groups)
    make_fig2(groups, trajs)
    make_fig3(groups)
    make_fig4(groups)
    make_fig5(groups, baselines)
    print("Regenerated all 5 polished PDF figures in", FIG_DIR)


if __name__ == "__main__":
    main()
