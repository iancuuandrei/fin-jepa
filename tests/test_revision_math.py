"""Independent numerical checks on the v3 data, regularizers and analytic slices."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from scipy.stats import beta, chi, norm

from fin_jepa.data.crypto_etl import compile_crypto_memmap_shard
from fin_jepa.data.databento_etl import (
    _complete_opra_bars,
    build_us_rth_bar_grid,
    compile_opra_frames_to_memmap,
)
from fin_jepa.data.memmap_store import GPUResidentVolLiquidityBatcher, MemmapVolLiquidityStore
from fin_jepa.eval.benchmark import compare_against_primary
from fin_jepa.losses.ou_likelihood import CoupledOUMixtureLoss
from fin_jepa.losses.polar_reg import PolarRegLoss, SIGRegLoss
from fin_jepa.models.baselines import LightGBMTabularBaseline
from fin_jepa.native.accel import (
    accumulate_opra_chunk_fast,
    bin_surface_and_gex_fast,
    finalize_surface_accum_fast,
)
from fin_jepa.surface.no_arbitrage import HardESSVISurfaceHead, SurfaceGrid

DAY = 86400 * 10**9
BAR = 300 * 10**9


@pytest.mark.parametrize("fallback", [False, True])
def test_actual_gamma_nominal_variance_and_latest_inventory(fallback: bool) -> None:
    grid = SurfaceGrid(n_tau=3, tau_days=(1, 4, 17))
    ke, te, tc = grid.binning()
    times = np.array([4, 1, 2, 5, 6])
    spot = np.full(5, 100.0)
    tau = np.array([0.25, 0.25, 0.25, 0.25, 6]) / 365
    vol = np.array([0.4, 0.6, 0.4, -1.0, 0.4])
    surface, mask, gex = bin_surface_and_gex_fast(
        np.array([0, 0, 0, 0, 1]),
        spot,
        spot,
        tau,
        vol,
        np.zeros(5),
        np.array([4.0, 1.0, -2.0, 5.0, 7.0]),
        n_steps=2,
        k_edges=ke,
        tau_edges=te,
        tau_centers=tc,
        contract_ids=np.array([10, 10, 11, 10, 10]),
        timestamps=times,
        force_python=fallback,
        contract_multiplier=1.0,
    )
    assert mask.sum() == 2
    assert surface[0, 0].sum() / tc[0] == pytest.approx((0.16 + 0.36 + 0.16) / 3)
    assert math.sqrt(surface[1, 0].sum() / tc[1]) == pytest.approx(0.4)
    gamma = norm.pdf(0.2 * np.sqrt(tau)) / (100 * 0.4 * np.sqrt(tau))
    assert np.allclose(gex, [3 * gamma[0] * 100, 7 * gamma[-1] * 100])
    assert np.expm1(surface[0, 3].sum()) == pytest.approx(7)
    assert np.expm1(surface[0, 2].sum()) == pytest.approx(gex[0])
    with pytest.raises(ValueError, match="tau_centers"):
        bin_surface_and_gex_fast(
            np.zeros(5),
            spot,
            spot,
            tau,
            vol,
            vol,
            vol,
            n_steps=1,
            k_edges=ke,
            tau_edges=te,
            tau_centers=np.ones(1),
        )


@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("chunk_size", [1, 2, 20])
def test_opra_split_bar_contract_snapshot_and_failed_last_mark(
    fallback: bool,
    chunk_size: int,
) -> None:
    grid = SurfaceGrid()
    ke, te, tc = grid.binning()
    starts = np.array([10 * DAY, 10 * DAY + BAR])
    expiry = int(starts[0] + DAY // 4)
    # Calls and puts at the same strike and expiry are separate contracts.
    # A bad final mark (price above spot) must not shadow a valid quote.
    data = np.array(
        [(starts[0] + j * BAR // 5, 1) for j in range(4)]
        + [(starts[0] + 4 * BAR // 5, 2), (starts[0] + 4 * BAR // 5, 1), (starts[1], 1)],
        dtype=[("ts_recv", "<i8"), ("iid", "i4")],
    )
    cells = len(starts) * grid.n_k * grid.n_tau
    sw, ss, sg, so = (np.zeros(cells) for _ in range(4))
    count, bg = np.zeros(cells, np.int32), np.zeros(2)
    chunks = (data[j : j + chunk_size] for j in range(0, len(data), chunk_size))
    for batch in _complete_opra_bars(chunks, starts, BAR):
        ts, iid = batch["ts_recv"], batch["iid"]
        t = (expiry - ts) / (365 * DAY)
        prices = 100 * (2 * norm.cdf(0.2 * np.sqrt(t)) - 1)
        prices[(iid == 1) & (ts == starts[0] + 4 * BAR // 5)] = 110
        accumulate_opra_chunk_fast(
            ts,
            prices,
            prices,
            np.full(len(ts), 100.0),
            np.full(len(ts), expiry),
            iid == 1,
            np.where(iid == 1, 50.0, -10.0),
            bar_start_ns=starts,
            bar_ns=BAR,
            spot_ts_ns=starts,
            spot_mid=np.array([100.0, 100.0]),
            k_edges=ke,
            tau_edges=te,
            tau_centers=tc,
            contract_ids=iid,
            contract_multiplier=100,
            acc_sum_w=sw,
            acc_sum_spd=ss,
            acc_sum_gex=sg,
            acc_sum_abs_oi=so,
            acc_cnt=count,
            acc_bar_gex=bg,
            force_python=fallback,
        )
    surf, mask, gex = finalize_surface_accum_fast(
        sw,
        ss,
        sg,
        so,
        count,
        bg,
        n_bars=2,
        n_k=grid.n_k,
        n_tau=grid.n_tau,
        force_python=fallback,
    )
    assert count.sum() == 6 and mask.sum() == 2
    assert np.allclose(np.sqrt(surf[:, 0].sum((1, 2)) / tc[0]), 0.40, atol=1e-6)
    assert np.allclose(np.expm1(surf[:, 3].sum((1, 2))), [60, 50])
    tv = (expiry - data["ts_recv"][[3, 4, 6]]) / (365 * DAY)
    unit = norm.pdf(0.2 * np.sqrt(tv)) / (100 * 0.4 * np.sqrt(tv)) * 1e4
    assert np.allclose(gex, [50 * unit[0] - 10 * unit[1], 50 * unit[2]], rtol=2e-6)
    assert np.allclose(np.expm1(surf[:, 2].sum((1, 2))), gex, rtol=2e-6)


def test_real_compilers_and_shard_migration(tmp_path: Path) -> None:
    start = int(pd.Timestamp("2024-01-01 02:00:00Z").timestamp() * 1000)
    trade = dict(
        instrument_name="BTC-1JAN24-42000-C",
        index_price=42000,
        direction="buy",
        iv=40.0,
        amount=2.0,
    )
    frame = pd.DataFrame(
        dict(transact_time=[start], price=[42000.0], quantity=[0.1], is_buyer_maker=[True])
    )
    compile_crypto_memmap_shard(
        deribit_trades=[dict(trade, timestamp=start + j) for j in [5, 1, 4]],
        agg_trades_df=frame,
        book_ticker_df=None,
        start_ts_ms=start,
        end_ts_ms=start + 300000,
        output_dir=tmp_path / "btc",
    )
    store = MemmapVolLiquidityStore(tmp_path / "btc")
    m, surf, _, micro, _, _ = store.open_arrays(verify_checksums=True)
    assert np.sqrt(float(surf[0, 0].sum()) * 365) == pytest.approx(0.4, abs=0.0002)
    assert np.expm1(float(surf[0, 3].sum())) == pytest.approx(6.0, rel=0.002)
    assert micro[0, 0, 6] < 0 and surf[0, 2].min() < 0
    assert m.schema_version == "navl-memmap-v3"
    del surf, micro, _
    path = store.root / "spreads.bin"
    path.write_bytes(bytes(4))
    with pytest.raises(ValueError, match="spreads.bin"):
        store.load_manifest(verify_checksums=True)
    meta = store.root / "manifest.json"
    old = json.loads(meta.read_text())
    old["schema_version"] = "navl-memmap-v2"
    meta.write_text(json.dumps(old))
    with pytest.raises(ValueError, match="Rebuild from raw"):
        GPUResidentVolLiquidityBatcher.from_memmap(store)

    ts = start * 10**6
    underlying = pd.DataFrame(
        [
            dict(
                timestamp_ns=ts,
                bid=99.0,
                ask=101.0,
                bid_qty=1,
                ask_qty=1,
                signed_ofi=1.0,
                dollar_vol=100.0,
            )
        ]
    )
    price = 100 * (2 * norm.cdf(0.2 * math.sqrt(0.25 / 365)) - 1)
    quote = dict(
        timestamp_ns=ts,
        expiry_ns=ts + DAY // 4,
        bid=price,
        ask=price,
        strike=100.0,
        spot=100.0,
        is_call=1,
        symbol="SPY_C",
    )
    compile_opra_frames_to_memmap(
        opra_df=pd.DataFrame([quote] * 5),
        prior_day_oi_df=pd.DataFrame([dict(symbol="SPY_C", signed_oi=25)]),
        underlying_df=underlying,
        output_dir=tmp_path / "spy",
    )
    _, surf, _, _, _, _ = MemmapVolLiquidityStore(tmp_path / "spy").open_arrays()
    assert np.sqrt(float(surf[0, 0].sum()) * 365) == pytest.approx(0.4, abs=0.0002)
    assert np.expm1(float(surf[0, 3].sum())) == pytest.approx(25.0, rel=0.002)


def test_gbdt_uses_signed_exposure_and_respects_mask() -> None:
    model = LightGBMTabularBaseline()
    x = torch.zeros(1, 2, 4, 16, 12)
    mask = torch.zeros(1, 2, 16, 12)
    mask[:, :, 3, 1] = 1
    x[:, :, 0] = 0.005
    x[:, :, 1] = 0.3
    x[:, :, 2] = 999
    x[0, :, 2, 3, 1] = torch.tensor([-2.0, 4.0])

    def feats() -> torch.Tensor:
        return model._extract_tabular_features(x, torch.zeros(1, 2, 32, 8), surface_mask=mask)[0]

    f = feats()
    assert torch.allclose(f[0, 29:32], torch.tensor([4.0, 1.0, 3.0]))
    x[:, :, 1] = -50
    x[:, :, 2, 5:] = -80
    assert torch.equal(f, feats())


def test_essvi_extreme_wings_and_interpolated_calendar() -> None:
    head = HardESSVISurfaceHead(4)
    grid = SurfaceGrid()
    with pytest.raises(ValueError):
        HardESSVISurfaceHead(4, safety_margin=2)
    with torch.no_grad():
        head.net[-1].bias[12:24] = 50
        head.net[-1].bias[24:] = -50
    z = torch.randn(2, 4)
    anchors = torch.tensor([[1.0e-6] + [1.0] * 11, [0.002 * j for j in range(1, 13)]])
    _, nodes = head(z, anchor_theta=anchors)
    assert nodes["rho"].max() > 0.98
    t = grid.tau_tensor()
    q = torch.sort(torch.cat([t, t[:-1] + 0.5 * t.diff(), t[:-1] + 0.83 * t.diff()])).values
    data = head.interpolate_params(nodes, q)
    th, psi, rho = data["theta"], data["psi"], data["rho"]
    for sign, wing in [(1, "u"), (-1, "v")]:
        w = data[wing]
        assert torch.allclose(psi * (1 + sign * rho), w, atol=2e-7)
        assert torch.all(w.diff() >= -1.0e-7)
        assert torch.all((w / th).diff() <= 1.0e-5)
    assert torch.all(psi * (1 + rho.abs()) < 4)
    assert torch.all(psi.square() * (1 + rho.abs()) <= 4 * th)
    k = torch.linspace(-20, 20, 401, dtype=torch.double)
    params = {key: value.double() for key, value in data.items()}
    w = head.evaluate_slices(params, k)
    assert w.min() > 0 and w.diff(dim=-1).min() > -1.0e-7
    th, psi, rho = [params[key][:, None] for key in ["theta", "psi", "rho"]]
    pk = psi * k[:, None]
    ref = 0.5 * (th + rho * pk + torch.sqrt((pk + rho * th) ** 2 + th**2 * (1 - rho**2)))
    assert torch.allclose(w, ref, atol=2e-6, rtol=2e-6)
    with pytest.raises(ValueError):
        head.interpolate_params(nodes, torch.tensor([0.0]))


def test_sigreg_matches_complex_ecf_integral() -> None:
    torch.manual_seed(321)
    z = torch.randn(32, 8)
    torch.manual_seed(22)
    dirs = torch.nn.functional.normalize(torch.randn(16, 8), dim=1)
    t = torch.linspace(-5, 5, 17)
    phi = torch.exp(1j * (z @ dirs.T)[..., None] * t).mean(0)
    g = torch.exp(-t * t / 2)
    ref = 32 * torch.trapezoid(g * (phi - g).abs().square(), t).mean()
    torch.manual_seed(22)
    assert torch.allclose(SIGRegLoss(num_slices=16)(z)["loss"], ref, atol=2e-6)


def test_polar_target_matches_independent_pair_loop() -> None:
    rng = np.random.default_rng(38)
    n, d = 7, 5
    x = rng.normal(size=(n, d))
    r = np.linalg.norm(x, axis=1)
    u = x / r[:, None]
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    cos = np.array([u[i] @ u[j] for i, j in pairs])
    ranks = cos.argsort().argsort()
    gaps = 2 * beta.ppf((ranks + 0.5) / len(pairs), (d - 1) / 2, (d - 1) / 2) - 1 - cos
    v = np.zeros_like(u)
    for (i, j), gap in zip(pairs, gaps, strict=True):
        v[i] += gap * (u[j] - u[i] * (u[i] @ u[j]))
        v[j] += gap * (u[i] - u[j] * (u[i] @ u[j]))
    c = np.array([v[i] @ u[j] + v[j] @ u[i] for i, j in pairs])
    moved = u + ((c @ gaps) / (c @ c)) * v
    target = (
        moved
        / np.linalg.norm(moved, axis=1)[:, None]
        * chi.ppf((r.argsort().argsort() + 0.5) / n, d)[:, None]
    )
    z = torch.tensor(x, dtype=torch.float32, requires_grad=True)
    loss = PolarRegLoss()(z)["loss"]
    loss.backward()
    assert z.grad is not None
    assert np.allclose(z.grad.numpy(), 2 * (x - target) / (n * d), atol=1.0e-6)


def test_ou_sparse_mixture_vs_full_multivariate_normal() -> None:
    torch.manual_seed(17)
    h = torch.tensor([1.0, 4.0, 15.0, 60.0])
    mu = torch.randn(2, 3, 4, 5, requires_grad=True)
    target = torch.randn(2, 4, 5)
    rates = torch.rand(2, 3, 6) + 0.02
    weights = torch.softmax(torch.randn(2, 3, 6), -1)
    gates = torch.tensor([[0.3, 0.7, 0.0], [0.0, 0.1, 0.9]])
    logscale = torch.randn(2, 3, 5) * 0.25
    out = CoupledOUMixtureLoss()(mu, rates, weights, gates, h, target, expert_log_scale=logscale)
    refs = []
    for b in range(2):
        terms = []
        for e in range(3):
            if gates[b, e] == 0:
                continue
            t = torch.cat([torch.zeros(1), h])
            full = (
                torch.exp(-(t[:, None] - t).abs()[..., None] * rates[b, e]) * weights[b, e]
            ).sum(-1)
            cov = full[1:, 1:] - torch.outer(full[1:, 0], full[0, 1:]) + torch.eye(4) * 1.0e-4
            sigma = torch.kron(cov.contiguous(), torch.diag(torch.exp(2 * logscale[b, e])))
            law = torch.distributions.MultivariateNormal(mu[b, e].flatten(), sigma)
            terms.append(gates[b, e].log() + law.log_prob(target[b].flatten()))
        refs.append(torch.logsumexp(torch.stack(terms), 0))
    ref = -torch.stack(refs).mean() / 20
    assert torch.allclose(out["loss"], ref, atol=2.0e-5)
    out["loss"].backward()
    assert mu.grad is not None and (mu.grad[gates == 0] == 0).all()


def test_actual_study_sessions_and_no_stale_sweep(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "scripts"))
    from experiment_supervisor import run_supervisor, validate_market_shards

    starts, days, _ = build_us_rth_bar_grid("2024-08-01", "2024-12-01")
    _, counts = np.unique(days, return_counts=True)
    assert list(counts[:-1]) == [78] * 84
    assert counts[-1] == 42
    assert starts[-1] == pd.Timestamp("2024-11-29T17:55:00Z").value
    for name in ("v3_queue_8m.yaml", "v3_queue_equities_8m.yaml"):
        q = root / "configs" / name
        cfg = yaml.safe_load(q.read_text(encoding="utf-8"))
        jobs = cfg["jobs"]
        assert len(jobs) == len({j["id"] for j in jobs}) == 15
        matched = [j for j in jobs if "_primary_" in j["id"] or "_a1_" in j["id"]]
        for reg in ("polar_reg", "sig_reg", "none"):
            assert sorted(j["seed"] for j in matched if j["regularizer"] == reg) == [13, 29, 47]
        for seed in [13, 29, 47]:
            trio = [
                {k: v for k, v in j.items() if k not in {"id", "regularizer", "polar_weight"}}
                for j in matched
                if j["seed"] == seed
            ]
            assert trio[0] == trio[1] == trio[2]
        with pytest.raises(ValueError, match="Missing market shards"):
            run_supervisor(queue_path=q, state_dir=tmp_path / "invalid")
    # The November clock must end at the early close.
    ts = starts[days == days[-1]] // 1_000_000
    assert len(ts) == 42
    for extra in [False, True]:
        clock = starts[starts >= pd.Timestamp("2024-11-01T00:00:00Z").value] // 1_000_000
        if extra:
            clock = np.r_[clock, clock[-1] + 300000 * np.arange(1, 37)]
        n = len(clock)
        shard = tmp_path / str(extra)
        MemmapVolLiquidityStore.write(
            shard,
            surfaces=np.ones((n, 4, 16, 12)),
            observed_mask=np.ones((n, 16, 12)),
            micro=np.ones((n, 32, 8)),
            spot_vol=np.ones(n),
            spreads=np.ones(n),
            training_cutoff="2024-11-30",
            market_information_as_of="2024-11-30",
            oi_information_as_of="2024-11-01",
            asset_id="SPY",
            bar_timestamps_ms=clock,
            bars_per_year=19656.0,
            trading_bars_per_day=78,
        )
        contract = dict(assets=["SPY"], months=["2024-11"], bars_per_day=78)
        if extra:
            with pytest.raises(ValueError, match="off-session"):
                validate_market_shards([shard], contract)
        else:
            validate_market_shards([shard], contract)


def test_paired_statistics_exclude_empty_windows_and_undersized_hedge_panels() -> None:
    def bundle(name: str, offset: float) -> SimpleNamespace:
        return SimpleNamespace(
            metrics=SimpleNamespace(name=name),
            window_iv_sq_err=np.r_[np.nan, np.arange(80.0) + offset],
            window_iv_sq_by_horizon={},
            window_liq_sq_err=np.arange(81.0) + offset,
            path_hedge_sq_pnl=np.arange(18.0) + offset,
        )

    primary = bundle("primary_seed13", 0.0)
    cmp = bundle("sig_seed13", 1.0)
    comparisons = compare_against_primary(primary, [cmp], block_len=15, n_replicates=50)
    assert [r.metric for r in comparisons] == ["iv_sq_err", "liq_sq_err"]
    assert comparisons[0].observations == 80
    assert all(r.mean_diff == 1.0 and min(r.fold_sizes) >= 2 * r.block_length for r in comparisons)
    cmp.window_iv_sq_err[1] = np.nan
    with pytest.raises(ValueError, match="Unpaired"):
        compare_against_primary(primary, [cmp])


def test_late_opra_bar_fails_before_double_counting() -> None:
    chunks = [np.array([(ts,)], dtype=[("ts_recv", "i8")]) for ts in [BAR * 2, BAR]]
    with pytest.raises(ValueError, match="out of bar order"):
        list(_complete_opra_bars(iter(chunks), np.array([BAR, 2 * BAR]), BAR))
