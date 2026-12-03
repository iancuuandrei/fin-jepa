"""Tests for v2 upgrades: per-tenor Hard eSSVI (0% arb), 7d HAR injection, anchor, Databento ETL."""

from __future__ import annotations

import dataclasses
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from fin_jepa.data.databento_etl import (
    build_us_rth_bar_grid,
    compile_databento_stores_streaming,
    compute_cont_kukanov_ofi,
    parse_occ_option_symbol,
)
from fin_jepa.data.memmap_store import GPUResidentVolLiquidityBatcher, MemmapVolLiquidityStore
from fin_jepa.data.synthetic import SyntheticVolLiquidityDataset
from fin_jepa.eval.benchmark import (
    _select_hedge_episode_origins,
    aggregate_multiseed_bundles,
    evaluate_model_on_batcher,
    format_benchmark_latex,
    format_benchmark_markdown,
)
from fin_jepa.models.baselines import (
    TRANSFORMER_PRESETS,
    CalibratedSSVIBaseline,
    StickyStrikePersistenceBaseline,
    SupervisedSameBackboneBaseline,
    SupervisedTransformerBaseline,
    UnconstrainedMLPJEPA,
)
from fin_jepa.models.navl_aw_jepa import MODEL_PRESETS, NAVLAWJEPA
from fin_jepa.native.accel import (
    accumulate_opra_chunk_fast,
    aggregate_bbo_subbars_chunk_fast,
    causal_ema_stats_fast,
    causal_subbar_ffill_fast,
    finalize_surface_accum_fast,
)
from fin_jepa.surface.no_arbitrage import (
    HardESSVISurfaceHead,
    SurfaceGrid,
    extract_causal_anchor_theta,
    static_arbitrage_diagnostics,
)


def _make_batcher(n_steps: int = 240, seed: int = 13) -> GPUResidentVolLiquidityBatcher:
    ctx_steps = 8
    horizons = (1, 4, 15, 60)
    ds = SyntheticVolLiquidityDataset(
        num_samples=n_steps,
        context_steps=ctx_steps,
        horizons=horizons,
        sub_steps=32,
        seed=seed,
    )
    gen = torch.Generator().manual_seed(seed + 101)
    total_t = n_steps + ctx_steps + max(horizons) + 2
    surfaces = torch.stack([ds._build_surface_step(t, gen) for t in range(total_t)], dim=0)
    micro = torch.stack([ds._build_micro_step(t, gen) for t in range(total_t)], dim=0)
    obs_mask = torch.ones((total_t, ds.grid.n_k, ds.grid.n_tau), dtype=torch.float32)
    seg = torch.zeros(total_t, dtype=torch.int64)
    seg[total_t // 2 :] = 1
    return GPUResidentVolLiquidityBatcher(
        surfaces=surfaces,
        observed_mask=obs_mask,
        micro=micro,
        spot_vol=ds.spot_vol[:total_t],
        spreads=ds.spread_series[:total_t],
        context_steps=ctx_steps,
        horizons=horizons,
        mask_ratio=0.55,
        device="cpu",
        dtype=torch.float32,
        segment_ids=seg,
    )


def test_hard_essvi_zero_arbitrage_and_per_tenor_skew_flexibility() -> None:
    """HardESSVISurfaceHead must guarantee 0.00% calendar & butterfly arb and independent skew."""
    torch.manual_seed(7)
    grid = SurfaceGrid()
    head = HardESSVISurfaceHead(in_dim=32, grid=grid, hidden_dim=64)
    # Randomize final weights (undo zero-init) to stress-test extreme parameter regimes
    with torch.no_grad():
        for p in head.parameters():
            p.normal_(0.0, 1.5)

    z = torch.randn(128, 32, requires_grad=True)
    w_free, params = head(z)
    diag = static_arbitrage_diagnostics(w_free, grid.k_tensor(), grid.tau_tensor())
    assert diag.calendar_violation_rate == 0.0
    assert diag.butterfly_violation_rate == 0.0
    assert diag.dupire_local_variance_min > 0.0
    # Confirm skew rho actually varies across tenors (unlike v1 global scalar rho!)
    rho = params["rho"]  # (128, 12)
    assert rho.shape == (128, grid.n_tau)
    assert float((rho.max(dim=-1).values - rho.min(dim=-1).values).mean().item()) > 0.05

    # Also test with causal ATM anchor_theta + verify finite gradients
    anchor = torch.cumsum(torch.rand(128, grid.n_tau) * 0.04 + 0.002, dim=-1)
    w_anc, _ = head(z, anchor_theta=anchor)
    diag_a = static_arbitrage_diagnostics(w_anc, grid.k_tensor(), grid.tau_tensor())
    assert diag_a.calendar_violation_rate == 0.0
    assert diag_a.butterfly_violation_rate == 0.0
    loss = torch.log(w_anc).mean()
    loss.backward()
    assert z.grad is not None and torch.isfinite(z.grad).all()


def test_extract_causal_anchor_theta_zero_mask_leakage() -> None:
    """Mutating masked-out cells in context_surface must not change anchor_theta by a single bit."""
    grid = SurfaceGrid()
    torch.manual_seed(11)
    ctx_s = torch.rand(16, 8, 4, grid.n_k, grid.n_tau) * 0.08 + 0.01
    mask = (torch.rand(16, 8, grid.n_k, grid.n_tau) < 0.45).float()
    a1 = extract_causal_anchor_theta(ctx_s, mask, grid)

    ctx_s_mut = ctx_s.clone()
    hidden = mask < 0.5
    ctx_s_mut[:, :, 0][hidden] = 99.0
    a2 = extract_causal_anchor_theta(ctx_s_mut, mask, grid)
    assert torch.allclose(a1, a2, atol=0.0)


def test_batcher_har_table_causality_and_segment_isolation() -> None:
    """Precomputed 7d HAR table must have zero future leakage and zero cross-segment bleed."""
    b1 = _make_batcher(n_steps=200, seed=13)
    mid = b1.n_steps // 2  # segment boundary (seg 0 -> seg 1)

    # Corrupt segment 0 strongly; verify segment 1's first bar HAR is unaffected!
    spot_mod = b1.spot_vol.clone()
    spot_mod[:mid] *= 10.0
    b2 = GPUResidentVolLiquidityBatcher(
        surfaces=b1.surfaces,
        observed_mask=b1.observed_mask,
        micro=b1.micro,
        spot_vol=spot_mod,
        spreads=b1.spreads,
        context_steps=b1.context_steps,
        horizons=b1.horizons,
        segment_ids=b1.segment_ids_cpu,
    )
    assert torch.allclose(b1.har_features_all[mid:], b2.har_features_all[mid:], atol=1e-6)

    # Corrupt future strictly after bar 40; verify bars [0..40] HAR are bit-identical!
    spot_fut = b1.spot_vol.clone()
    spot_fut[41:] *= 10.0
    b3 = GPUResidentVolLiquidityBatcher(
        surfaces=b1.surfaces,
        observed_mask=b1.observed_mask,
        micro=b1.micro,
        spot_vol=spot_fut,
        spreads=b1.spreads,
        context_steps=b1.context_steps,
        horizons=b1.horizons,
        segment_ids=b1.segment_ids_cpu,
    )
    assert torch.allclose(b1.har_features_all[:41], b3.har_features_all[:41], atol=0.0)


def test_v2_models_forward_backward_zero_arb_and_v1_compat(tmp_path: Path) -> None:
    """All v2 models train with 0.00% arb & v1/v2 checkpoints evaluate side-by-side cleanly."""
    batcher = _make_batcher(n_steps=240, seed=13)
    batch = batcher.sample_batch(16, generator=torch.Generator().manual_seed(5))
    assert batch["context_har"].shape == (16, 12)

    v2_cfg = dataclasses.replace(
        MODEL_PRESETS["tiny"],
        polar_weight=0.05,
        transition_loss="ou_gmm",
        surface_head_type="essvi",
        use_har_context=True,
        use_surface_anchor=True,
    )
    jepa_v2 = NAVLAWJEPA(v2_cfg)
    same_v2 = SupervisedSameBackboneBaseline(v2_cfg)
    mlp_v2 = UnconstrainedMLPJEPA(v2_cfg)
    t_cfg_v2 = dataclasses.replace(
        TRANSFORMER_PRESETS["tiny"],
        use_hard_ssvi=True,
        surface_head_type="essvi",
        use_har_context=True,
        use_surface_anchor=True,
    )
    trans_v2 = SupervisedTransformerBaseline(t_cfg_v2)

    for name, mod in (
        ("jepa_v2", jepa_v2),
        ("same_v2", same_v2),
        ("mlp_v2", mlp_v2),
        ("trans_v2", trans_v2),
    ):
        out = mod(
            batch["context_surface"],
            batch["context_micro"],
            batch["future_surface"],
            batch["future_micro"],
            surface_mask=batch["surface_mask"],
            future_liquidity_targets=batch["future_liquidity_targets"],
            context_har=batch["context_har"],
        )
        assert torch.isfinite(out["loss"]), f"Non-finite loss in {name}"
        out["loss"].backward()
        if name != "mlp_v2":
            arb = static_arbitrage_diagnostics(
                out["w_fut_hat"], mod.grid.k_tensor(), mod.grid.tau_tensor()
            )
            assert arb.calendar_violation_rate == 0.0, f"Cal arb in {name}"
            assert arb.butterfly_violation_rate == 0.0, f"Bfly arb in {name}"

    # Verify v1 + v2 checkpoints coexist & evaluate cleanly via CLI
    repo_root = Path(__file__).resolve().parents[1]
    ckpt_v1 = tmp_path / "ckpts" / "v1_ssvi"
    ckpt_v2 = tmp_path / "ckpts" / "v2_essvi_har"
    common = [
        "--preset",
        "tiny",
        "--transition-loss",
        "ou_gmm",
        "--synthetic-steps",
        "420",
        "--val-fraction",
        "0.15",
        "--test-fraction",
        "0.15",
        "--purge-bars",
        "70",
        "--batch-size",
        "16",
        "--max-steps",
        "2",
        "--eval-every",
        "2",
        "--eval-batches",
        "1",
        "--log-every",
        "2",
        "--cpu",
        "--no-compile",
    ]
    subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "colab_train_blackwell.py"),
            *common,
            "--output-dir",
            str(ckpt_v1),
        ],
        check=True,
        cwd=str(repo_root),
    )
    subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "colab_train_blackwell.py"),
            *common,
            "--polar-weight",
            "0.05",
            "--surface-head",
            "essvi",
            "--use-har-context",
            "--use-surface-anchor",
            "--output-dir",
            str(ckpt_v2),
        ],
        check=True,
        cwd=str(repo_root),
    )
    subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "evaluate_benchmark.py"),
            "--checkpoints-dir",
            str(tmp_path / "ckpts"),
            "--synthetic-steps",
            "420",
            "--val-fraction",
            "0.15",
            "--test-fraction",
            "0.15",
            "--purge-bars",
            "70",
            "--batch-size",
            "32",
            "--max-eval-windows",
            "32",
            "--max-hedge-paths",
            "6",
            "--hedge-episode-len",
            "6",
            "--bootstrap-reps",
            "100",
            "--skip-classical-baselines",
            "--output-dir",
            str(tmp_path / "eval_v1_v2"),
            "--cpu",
        ],
        check=True,
        cwd=str(repo_root),
    )
    assert (tmp_path / "eval_v1_v2" / "paper_tables.md").exists()


def test_occ_parser_ofi_and_databento_dry_run_cli() -> None:
    """OCC parser, Cont-Kukanov OFI, and Databento dry-run CLI work cleanly offline."""
    p_call = parse_occ_option_symbol("SPY   240621C00540000")
    assert p_call is not None
    assert p_call.root == "SPY"
    assert p_call.is_call is True
    assert abs(p_call.strike - 540.0) < 1e-6

    p_put = parse_occ_option_symbol("QQQ241220P00485500")
    assert p_put is not None
    assert p_put.root == "QQQ"
    assert p_put.is_call is False
    assert abs(p_put.strike - 485.5) < 1e-6
    assert parse_occ_option_symbol("INVALID") is None

    bid = np.array([100.0, 100.0, 100.01, 99.99])
    bq = np.array([10.0, 15.0, 8.0, 12.0])
    ask = np.array([100.02, 100.02, 100.03, 100.01])
    aq = np.array([10.0, 8.0, 9.0, 14.0])
    ofi = compute_cont_kukanov_ofi(bid, bq, ask, aq)
    assert ofi.shape == (4,)
    assert ofi[0] == 0.0
    assert ofi[1] == (15.0 - 10.0) - (8.0 - 10.0)  # +7.0 net buying pressure

    repo_root = Path(__file__).resolve().parents[1]
    res = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "databento_equities_etl.py"),
            "--symbols",
            "SPY",
            "QQQ",
            "--start-date",
            "2024-06-01",
            "--end-date",
            "2024-12-01",
        ],
        check=True,
        capture_output=True,
        text=True,
        cwd=str(repo_root),
    )
    assert "databento_cost_plan" in res.stdout


def test_cpp20_streaming_etl_kernels_match_python_fallback() -> None:
    """New C++20 BBO, OPRA streaming, causal ffill, and EMA kernels must match Python exactness."""
    bar_starts, _, _ = build_us_rth_bar_grid("2024-06-18", "2024-06-19", bar_minutes=5)
    n_bars = int(bar_starts.size)
    assert n_bars == 78
    bar_ns = 5 * 60 * 1_000_000_000
    sub_steps = 32
    total_sub = n_bars * sub_steps

    rng = np.random.default_rng(42)
    # Generate 2,000 sorted 1s quotes across the session (split into 2 streaming chunks!)
    ts_list = np.sort(
        rng.integers(int(bar_starts[0]), int(bar_starts[-1]) + bar_ns, size=2000, dtype=np.int64)
    )
    mid_walk = 540.0 + np.cumsum(rng.normal(0.0, 0.02, size=2000))
    bid_px = mid_walk - 0.01
    ask_px = mid_walk + 0.01
    bid_sz = rng.integers(1, 50, size=2000).astype(np.float64)
    ask_sz = rng.integers(1, 50, size=2000).astype(np.float64)

    def _run_bbo(force_py: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        prev_st = np.zeros(5, dtype=np.float64)
        prev_ts = np.zeros(1, dtype=np.int64)
        l_mid = np.full(total_sub, np.nan, dtype=np.float64)
        l_ts = np.full(total_sub, -1, dtype=np.int64)
        spd_s = np.zeros(total_sub, dtype=np.float64)
        imb_s = np.zeros(total_sub, dtype=np.float64)
        ofi_s = np.zeros(total_sub, dtype=np.float64)
        dv_s = np.zeros(total_sub, dtype=np.float64)
        cnt_s = np.zeros(total_sub, dtype=np.int64)
        for lo, hi in ((0, 900), (900, 2000)):
            aggregate_bbo_subbars_chunk_fast(
                ts_list[lo:hi],
                bid_px[lo:hi],
                ask_px[lo:hi],
                bid_sz[lo:hi],
                ask_sz[lo:hi],
                bar_start_ns=bar_starts,
                bar_ns=bar_ns,
                sub_steps=sub_steps,
                prev_state=prev_st,
                prev_ts_ns=prev_ts,
                sub_last_mid=l_mid,
                sub_last_ts=l_ts,
                sub_spd_sum=spd_s,
                sub_imb_sum=imb_s,
                sub_ofi_sum=ofi_s,
                sub_dv_sum=dv_s,
                sub_cnt=cnt_s,
                force_python=force_py,
            )
        return l_mid, ofi_s, spd_s, cnt_s

    c_mid, c_ofi, c_spd, c_cnt = _run_bbo(False)
    p_mid, p_ofi, p_spd, p_cnt = _run_bbo(True)
    assert np.array_equal(c_cnt, p_cnt)
    assert np.allclose(c_ofi, p_ofi, atol=1e-10)
    assert np.allclose(c_spd, p_spd, atol=1e-10)
    assert np.allclose(np.nan_to_num(c_mid), np.nan_to_num(p_mid), atol=1e-10)

    # Causal ffill with overnight session reset + EMA abs_scale & zscore parity
    reset = np.zeros(total_sub, dtype=np.int8)
    reset[0] = 1
    reset[total_sub // 2] = 1
    spd_raw = np.where(c_cnt > 0, c_spd / np.maximum(c_cnt, 1), np.nan)
    cm, cr, cs = causal_subbar_ffill_fast(c_mid, spd_raw, session_reset=reset, force_python=False)
    pm, pr, ps = causal_subbar_ffill_fast(c_mid, spd_raw, session_reset=reset, force_python=True)
    assert np.allclose(cm, pm, atol=1e-12)
    assert np.allclose(cr, pr, atol=1e-12)
    assert np.allclose(cs, ps, atol=1e-12)
    assert cr[total_sub // 2] == 0.0  # Session open resets return cleanly

    x = rng.normal(0.5, 2.0, size=500)
    for mode in (0, 1):
        c_e = causal_ema_stats_fast(x, halflife=32.0, prior_mean=1.0, mode=mode, force_python=False)
        p_e = causal_ema_stats_fast(x, halflife=32.0, prior_mean=1.0, mode=mode, force_python=True)
        assert np.allclose(c_e, p_e, atol=1e-11)

    # Streaming OPRA accumulator C++ vs Python parity
    grid = SurfaceGrid()
    k_edges = np.linspace(grid.k_min, grid.k_max, grid.n_k + 1, dtype=np.float64)
    tc = grid.tau_tensor().numpy().astype(np.float64)
    tau_edges = np.concatenate(([0.0], 0.5 * (tc[:-1] + tc[1:]), [tc[-1] * 1.5]))
    o_ts = bar_starts[:10] + 60_000_000_000
    o_strikes = np.full(10, 540.0)
    o_exp = o_ts + int(30 * 86400 * 1e9)
    o_call = np.ones(10, dtype=np.int32)
    o_bid = np.full(10, 12.0)
    o_ask = np.full(10, 12.4)
    o_oi = np.full(10, 500.0)
    sp_ts = bar_starts[:10] + 10_000_000_000
    sp_mid = np.full(10, 540.0)

    def _run_opra(force_py: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cells = n_bars * grid.n_k * grid.n_tau
        sw = np.zeros(cells, dtype=np.float64)
        ss = np.zeros(cells, dtype=np.float64)
        sg = np.zeros(cells, dtype=np.float64)
        so = np.zeros(cells, dtype=np.float64)
        sc = np.zeros(cells, dtype=np.int32)
        bg = np.zeros(n_bars, dtype=np.float64)
        accumulate_opra_chunk_fast(
            o_ts,
            o_bid,
            o_ask,
            o_strikes,
            o_exp,
            o_call,
            o_oi,
            bar_start_ns=bar_starts,
            bar_ns=bar_ns,
            spot_ts_ns=sp_ts,
            spot_mid=sp_mid,
            k_edges=k_edges,
            tau_edges=tau_edges,
            contract_multiplier=100.0,
            acc_sum_w=sw,
            acc_sum_spd=ss,
            acc_sum_gex=sg,
            acc_sum_abs_oi=so,
            acc_cnt=sc,
            acc_bar_gex=bg,
            force_python=force_py,
        )
        return finalize_surface_accum_fast(
            sw,
            ss,
            sg,
            so,
            sc,
            bg,
            n_bars=n_bars,
            n_k=grid.n_k,
            n_tau=grid.n_tau,
            force_python=force_py,
        )

    csf, cmk, cgx = _run_opra(False)
    psf, pmk, pgx = _run_opra(True)
    assert np.allclose(csf, psf, atol=1e-4)
    assert np.array_equal(cmk, pmk)
    assert np.allclose(cgx, pgx, rtol=1e-4, atol=1e-3)
    assert float(cmk.sum()) >= 10.0


class _MockDBNStore:
    """Minimal in-memory mock matching Databento DBNStore.to_ndarray(count=...) + mappings."""

    def __init__(self, arr: np.ndarray, mappings: dict[str, list[dict[str, str]]] | None = None):
        self._arr = arr
        self.mappings = mappings or {}

    def to_ndarray(self, *, count: int = 500_000):  # type: ignore[no-untyped-def]
        for lo in range(0, len(self._arr), count):
            yield self._arr[lo : lo + count]


def test_databento_streaming_rth_definition_t1_oi_and_sentinel_guard(tmp_path: Path) -> None:
    """Streaming Databento compiler handles DST RTH, holidays, recycled IIDs, T-1 OI & UNDEF."""
    # Tue 2024-06-18 active, Wed 2024-06-19 Juneteenth holiday (dropped), Thu 2024-06-20 active
    t_day1_open = int(datetime(2024, 6, 18, 13, 30, 0, tzinfo=UTC).timestamp() * 1e9)
    t_day3_open = int(datetime(2024, 6, 20, 13, 30, 0, tzinfo=UTC).timestamp() * 1e9)
    t_premarket = int(datetime(2024, 6, 18, 8, 0, 0, tzinfo=UTC).timestamp() * 1e9)
    t_afterhours = int(datetime(2024, 6, 18, 22, 0, 0, tzinfo=UTC).timestamp() * 1e9)
    undef_px = np.iinfo(np.int64).max
    undef_qty = np.iinfo(np.int64).max

    bbo_dt = np.dtype(
        [
            ("ts_recv", "<i8"),
            ("instrument_id", "<u4"),
            ("bid_px_00", "<i8"),
            ("ask_px_00", "<i8"),
            ("bid_sz_00", "<u4"),
            ("ask_sz_00", "<u4"),
        ]
    )
    u_rows = []
    # Pre-market, after-hours, UNDEF sentinel, and other ticker (QQQ iid=20) must all be filtered!
    u_rows.append((t_premarket, 10, int(540.0 * 1e9), int(540.02 * 1e9), 10, 10))
    u_rows.append((t_afterhours, 10, int(540.0 * 1e9), int(540.02 * 1e9), 10, 10))
    u_rows.append((t_day1_open + 10_000_000_000, 10, undef_px, undef_px, 10, 10))
    u_rows.append((t_day1_open + 10_000_000_000, 20, int(480.0 * 1e9), int(480.02 * 1e9), 10, 10))
    # Active SPY RTH quotes on Day 1 (full 78 bars) & Day 3 (full 78 bars)
    for d_open, spot_base in ((t_day1_open, 540.0), (t_day3_open, 550.0)):
        for b in range(78):
            ts_b = d_open + b * 300_000_000_000 + 30_000_000_000
            px = spot_base + 0.02 * np.sin(b * 0.2)
            u_rows.append((ts_b, 10, int((px - 0.01) * 1e9), int((px + 0.01) * 1e9), 20, 18))
            u_rows.append(
                (
                    ts_b + 60_000_000_000,
                    10,
                    int((px - 0.005) * 1e9),
                    int((px + 0.015) * 1e9),
                    25,
                    15,
                )
            )
    u_arr = np.array(u_rows, dtype=bbo_dt)
    u_arr.sort(order="ts_recv")
    itch_store = _MockDBNStore(
        u_arr,
        mappings={
            "SPY": [{"start_date": "2024-06-18", "end_date": "2024-06-21", "symbol": "10"}],
            "QQQ": [{"start_date": "2024-06-18", "end_date": "2024-06-21", "symbol": "20"}],
        },
    )

    # OPRA definitions: SAME instrument_id=1001 recycled from 540 Call on Day 1 -> 550 Put on Day 3!
    def_dt = np.dtype(
        [
            ("ts_recv", "<i8"),
            ("instrument_id", "<u4"),
            ("raw_symbol", "S24"),
            ("asset", "S8"),
            ("strike_price", "<i8"),
            ("expiration", "<i8"),
            ("instrument_class", "S1"),
        ]
    )
    exp_ns = int(datetime(2024, 7, 19, 20, 0, 0, tzinfo=UTC).timestamp() * 1e9)
    def_arr = np.array(
        [
            (t_day1_open, 1001, b"SPY   240719C00540000", b"SPY", int(540.0 * 1e9), exp_ns, b"C"),
            (t_day3_open, 1001, b"SPY   240719P00550000", b"SPY", int(550.0 * 1e9), exp_ns, b"P"),
            (t_day3_open, 1002, b"SPY   240719C00540000", b"SPY", int(540.0 * 1e9), exp_ns, b"C"),
        ],
        dtype=def_dt,
    )
    def_store = _MockDBNStore(def_arr)

    # OPRA statistics: Day 1 closing OI = 5000 on 540C (available Day 3 as T-1, NOT Day 1!),
    # Day 3 closing OI = 99999 on 550P (must NOT leak into Day 3 intraday!), plus UNDEF sentinel.
    st_dt = np.dtype(
        [("ts_recv", "<i8"), ("instrument_id", "<u4"), ("stat_type", "<u2"), ("quantity", "<i8")]
    )
    st_arr = np.array(
        [
            (t_day1_open + 7 * 3600 * 10**9, 1001, 9, 5000),  # Day 1 540C OI=5000
            (t_day1_open + 7 * 3600 * 10**9, 1001, 9, undef_qty),  # sentinel ignored
            (t_day3_open + 7 * 3600 * 10**9, 1001, 9, 99999),  # Day 3 550P OI (must NOT leak!)
        ],
        dtype=st_dt,
    )
    stats_store = _MockDBNStore(st_arr)

    # OPRA cbbo-1m quotes on Day 1 (iid=1001 -> 540C) & Day 3 (iid=1001 -> 550P, iid=1002 -> 540C)
    o_rows = [
        (t_day1_open + 120_000_000_000, 1001, int(11.8 * 1e9), int(12.2 * 1e9), 50, 50),
        (t_day1_open + 120_000_000_000, 1001, undef_px, undef_px, 50, 50),
        (t_day3_open + 120_000_000_000, 1001, int(11.5 * 1e9), int(11.9 * 1e9), 50, 50),
        (t_day3_open + 120_000_000_000, 1002, int(18.0 * 1e9), int(18.4 * 1e9), 50, 50),
    ]
    cbbo_store = _MockDBNStore(np.array(o_rows, dtype=bbo_dt))

    shard_dir = tmp_path / "spy_2024_06"
    manifest = compile_databento_stores_streaming(
        itch_store=itch_store,
        opra_cbbo_store=cbbo_store,
        opra_def_store=def_store,
        opra_stats_store=stats_store,
        output_dir=shard_dir,
        asset_id="SPY",
        start_date="2024-06-18",
        end_date="2024-06-21",
        training_cutoff="2024-06-21",
        oi_information_as_of="2024-06-17",
        chunk_size=128,
        allow_empty=False,
    )
    assert manifest is not None
    # Juneteenth holiday dropped -> exactly 2 active days * 78 bars = 156 bars!
    assert manifest.n_steps == 156
    assert manifest.valid_bars == 156
    assert manifest.bars_per_year == 19656.0
    assert manifest.trading_bars_per_day == 78
    assert manifest.has_bar_timestamps is True

    store = MemmapVolLiquidityStore(shard_dir)
    _, surf, om, micro, rv, spd = store.open_arrays(verify_checksums=True)
    ts_ms = store.open_bar_timestamps_ms(manifest)
    assert ts_ms.shape == (156,)
    assert int(ts_ms[0]) == t_day1_open // 1_000_000
    assert int(ts_ms[78]) == t_day3_open // 1_000_000
    # Day 1 bar 0 has observed option surface, but Day 1 OI must be 0 (strictly T-1!)
    assert float(om[0].sum()) >= 1.0
    assert abs(float(surf[0, 2].sum())) == 0.0
    # Day 3 bar 78 has options AND positive GEX from Day 1's T-1 OI on 540C (not Day 3 550P!)
    assert float(om[78].sum()) >= 1.0
    assert float(surf[78, 2].max()) > 0.0
    assert np.isfinite(micro).all() and np.isfinite(rv).all() and np.isfinite(spd).all()


def test_equities_weekend_purged_splits_multiseed_and_per_asset_tables(tmp_path: Path) -> None:
    """Multi-asset RTH shards have zero weekend target leakage + multi-seed & per-asset tables."""
    # Build 2 RTH assets (SPY & QQQ) over 10 trading days (2 weeks across a weekend!)
    starts_ns, _, _ = build_us_rth_bar_grid("2024-06-03", "2024-06-17", bar_minutes=5)
    ts_ms = (starts_ns // 1_000_000).astype(np.int64)
    n_steps = int(ts_ms.size)  # 10 weekdays * 78 = 780 bars
    grid = SurfaceGrid()

    shard_dirs: list[Path] = []
    for a_idx, sym in enumerate(("SPY", "QQQ")):
        rng = np.random.default_rng(100 + a_idx)
        s_dir = tmp_path / f"{sym.lower()}_2024_06"
        surf = np.zeros((n_steps, 4, grid.n_k, grid.n_tau), dtype=np.float32)
        tau_np = grid.tau_tensor().numpy()
        surf[:, 0] = (0.18 + 0.03 * a_idx) ** 2 * tau_np[None, None, :]
        om = np.ones((n_steps, grid.n_k, grid.n_tau), dtype=np.float32)
        micro = rng.normal(0.0, 0.2, size=(n_steps, 32, 8)).astype(np.float32)
        rv = np.full(n_steps, 0.16 + 0.02 * a_idx, dtype=np.float32)
        spd = np.full(n_steps, 1.5e-4, dtype=np.float32)
        MemmapVolLiquidityStore.write(
            s_dir,
            surfaces=surf,
            observed_mask=om,
            micro=micro,
            spot_vol=rv,
            spreads=spd,
            bar_timestamps_ms=ts_ms,
            training_cutoff="2024-06-17",
            market_information_as_of="2024-06-17T00:00:00Z",
            oi_information_as_of="2024-06-02",
            asset_id=sym,
            bar_minutes=5,
            bars_per_year=19656.0,
            trading_bars_per_day=78,
        )
        shard_dirs.append(s_dir)

    full = GPUResidentVolLiquidityBatcher.from_memmaps(
        shard_dirs,
        context_steps=8,
        horizons=(1, 4, 15, 60),
        device="cpu",
        dtype=torch.float32,
        verify_checksums=True,
    )
    assert full.bars_per_year == 19656.0
    assert full.trading_bars_per_day == 78
    assert set(full.asset_names) == {"SPY", "QQQ"}

    splits = full.build_purged_walkforward_splits(
        val_fraction=0.20, test_fraction=0.20, purge_bars=70
    )
    assert "train" in splits and "val" in splits and "test" in splits
    assert full.bar_timestamps_ms is not None
    tr_orig = splits["train"].valid_origin_indices_cpu
    va_orig = splits["val"].valid_origin_indices_cpu
    te_orig = splits["test"].valid_origin_indices_cpu
    # Strict zero-leakage invariant across weekends & cross-asset SPY+QQQ simultaneously!
    tr_max_end = int(full.bar_timestamps_ms[tr_orig + full.window_len - 1].max().item())
    va_min_start = int(full.bar_timestamps_ms[va_orig].min().item())
    va_max_end = int(full.bar_timestamps_ms[va_orig + full.window_len - 1].max().item())
    te_min_start = int(full.bar_timestamps_ms[te_orig].min().item())
    assert tr_max_end < va_min_start
    assert va_max_end < te_min_start

    # Verify multi-seed aggregation + per-asset Markdown & LaTeX table formatting
    test_b = splits["test"]
    sticky = StickyStrikePersistenceBaseline(n_horizons=4, grid=grid)
    b13 = evaluate_model_on_batcher(
        sticky, test_b, name="v2_primary_seed13", max_eval_windows=32, max_hedge_paths=4
    )
    b29 = evaluate_model_on_batcher(
        sticky, test_b, name="v2_primary_seed29", max_eval_windows=32, max_hedge_paths=4
    )
    ms = aggregate_multiseed_bundles([b13, b29])
    assert len(ms) == 1 and ms[0]["group"] == "v2_primary" and ms[0]["n_seeds"] == 2

    per_asset = {}
    for a_name in test_b.asset_names:
        sub_b = test_b.filter_by_asset(a_name)
        assert sub_b is not None
        per_asset[a_name] = [
            evaluate_model_on_batcher(
                sticky, sub_b, name="v2_primary_seed13", max_eval_windows=16, max_hedge_paths=2
            ).metrics
        ]
    md = format_benchmark_markdown([b13, b29], per_asset_metrics=per_asset)
    tex = format_benchmark_latex([b13, b29], per_asset_metrics=per_asset)
    assert "Table 4: Multi-Seed Aggregate Summary" in md
    assert "Table 5: Per-Asset Out-of-Sample Generalization Breakdown" in md
    assert "\\label{tab:multiseed}" in tex and "\\label{tab:per_asset}" in tex


def test_low_vol_spy_missing_tenors_no_crypto_smear_and_rth_hedge_stride() -> None:
    """Missing tenors on 13% IV SPY must interpolate cleanly (~13%, not 55%) with 0% arb."""
    grid = SurfaceGrid()
    tau = grid.tau_tensor().view(1, 1, 1, grid.n_tau)
    k = grid.k_tensor().view(1, 1, grid.n_k, 1)
    # Realistic 13% ATM SPY surface with modest equity put skew
    iv_true = 0.13 + 0.15 * torch.relu(-k) + 0.04 * k.abs()
    w_true = (iv_true.square() * tau).expand(16, 8, grid.n_k, grid.n_tau)
    ctx_surf = torch.zeros((16, 8, 4, grid.n_k, grid.n_tau), dtype=torch.float32)
    ctx_surf[:, :, 0] = w_true
    ctx_micro = torch.zeros((16, 8, 32, 8), dtype=torch.float32)

    # Completely drop intermediate tenors (e.g. missing listed expiries j=2, 5, 8)
    mask = torch.ones((16, 8, grid.n_k, grid.n_tau), dtype=torch.float32)
    for drop_j in (2, 5, 8):
        mask[:, :, :, drop_j] = 0.0

    # 1. Adaptive causal anchor must stay ~13% IV across ALL tenors (no 55% cummax smear!)
    anchor = extract_causal_anchor_theta(ctx_surf, mask, grid)
    anchor_iv_pct = torch.sqrt(anchor / grid.tau_tensor().view(1, -1)) * 100.0
    assert float((anchor_iv_pct - 13.0).abs().max().item()) < 2.0

    # Mutating masked-out tenors must cause ZERO bit change
    ctx_mut = ctx_surf.clone()
    ctx_mut[:, :, 0][mask < 0.5] = 9.0
    anchor_mut = extract_causal_anchor_theta(ctx_mut, mask, grid)
    assert torch.allclose(anchor, anchor_mut, atol=0.0)

    # 2. HardESSVISurfaceHead at zero-init must immediately match ~13% IV with 0.00% arb
    head = HardESSVISurfaceHead(in_dim=32, grid=grid, hidden_dim=64)
    w_hat, _ = head(torch.zeros((16, 32)), anchor_theta=anchor)
    atm_idx = int(torch.argmin(grid.k_tensor().abs()).item())
    hat_atm_iv = torch.sqrt(w_hat[:, atm_idx, :] / grid.tau_tensor().view(1, -1)) * 100.0
    assert float((hat_atm_iv - 13.0).abs().mean().item()) < 1.0
    assert float((hat_atm_iv - 13.0).abs().max().item()) < 3.0
    arb_e = static_arbitrage_diagnostics(w_hat, grid.k_tensor(), grid.tau_tensor())
    assert arb_e.calendar_violation_rate == 0.0
    assert arb_e.butterfly_violation_rate == 0.0

    # 3. Calibrated SSVI (via StickyStrike) must also stay near 13% IV (not 27%!) with 0.00% arb
    ssvi = CalibratedSSVIBaseline(n_horizons=4, grid=grid)
    out_s = ssvi(ctx_surf, ctx_micro, surface_mask=mask)
    ssvi_atm_iv = (
        torch.sqrt(out_s["w_ctx_hat"][:, atm_idx, :] / grid.tau_tensor().view(1, -1)) * 100.0
    )
    assert float((ssvi_atm_iv - 13.0).abs().max().item()) < 2.0
    arb_s = static_arbitrage_diagnostics(out_s["w_fut_hat"], grid.k_tensor(), grid.tau_tensor())
    assert arb_s.calendar_violation_rate == 0.0
    assert arb_s.butterfly_violation_rate == 0.0

    # 4. Short RTH-length split (~600 origins) must step down stride to yield >= 16 hedge paths
    rth_batcher = _make_batcher(n_steps=700, seed=31)
    paths, chosen_stride = _select_hedge_episode_origins(
        rth_batcher, episode_len=13, step_stride=12, max_paths=128, min_paths=16
    )
    assert len(paths) >= 16
    assert chosen_stride < 12
