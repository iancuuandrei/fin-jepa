"""Independent SPY/QQQ liquidity experiment on local 2024 v2 microstructure shards.

The option surfaces, masks, and gamma-derived channels never enter this study.
Run from the repository root with the package installed. No market data API is used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from fin_jepa.data.databento_etl import build_us_rth_bar_grid
from fin_jepa.data.memmap_store import GPUResidentVolLiquidityBatcher as Pool
from fin_jepa.eval.benchmark import binary_auroc, spearman_rank_corr
from fin_jepa.models.navl_aw_jepa import MODEL_PRESETS, NAVLAWJEPA
from fin_jepa.runtime.checkpointing import (
    config_sha256,
    load_verified_checkpoint,
    save_atomic_checkpoint,
)
from fin_jepa.runtime.resilient_io import atomic_write_json

ASSETS = ("QQQ", "SPY")
REGS = ("polar_reg", "sig_reg", "none")
SEEDS = (13, 29, 47)
HORIZONS = (1, 4, 15, 60)
CONTEXT = 8
STUDY = "equities_liquidity_only_v1"


def _month(path: Path, asset: str, month: int) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    meta = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    expected = dict(
        schema_version="navl-memmap-v2",
        asset_id=asset,
        bar_minutes=5,
        l_sub=32,
        c_micro=8,
        dtype="float16",
        has_bar_timestamps=True,
        trading_bars_per_day=78,
        has_valid_bar_mask=True,
    )
    if any(meta.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Incompatible v2 input: {path.name}")
    n = int(meta["n_steps"])
    digest = hashlib.sha256()

    def read(name: str, dtype: str, *shape: int) -> np.ndarray:
        raw = (path / f"{name}.bin").read_bytes()
        if len(raw) != n * math.prod(shape) * np.dtype(dtype).itemsize:
            raise ValueError(f"Bad length for {path.name}/{name}")
        if name == "micro" and hashlib.sha256(raw).hexdigest() != meta["micro_sha256"]:
            raise ValueError(f"Bad micro checksum: {path.name}")
        digest.update(raw)
        return np.frombuffer(raw, dtype=dtype).reshape(n, *shape)

    stamps = read("bar_timestamps_ms", "<i8")
    grid = build_us_rth_bar_grid(f"2024-{month:02}-01", f"2024-{month + 1:02}-01")[0] // 1_000_000
    # The only known extra interval is the 36 bars after the Nov 29 early close.
    extra = np.arange(1, 37) * 300_000 + grid[-1] if month == 11 else np.array([], dtype="i8")
    if not (np.array_equal(stamps, grid) or np.array_equal(stamps, np.r_[grid, extra])):
        raise ValueError(f"Unexpected or missing exchange timestamps: {path.name}")
    stop = len(grid)
    mask = read("valid_bar_mask", "u1")
    if not np.isin(mask, [0, 1]).all() or int(mask.sum()) != meta["valid_bars"]:
        raise ValueError(f"Invalid active-bar mask: {path.name}")
    micro = read("micro", "<f2", 32, 8)[:stop, :, :6].astype(np.float32)
    rv = read("spot_vol", "<f4")[:stop]
    spread = read("spreads", "<f4")[:stop]
    if (
        not all(np.isfinite(a).all() for a in (micro, rv, spread))
        or np.any(rv <= 0)
        or np.any(spread <= 0)
        or not np.allclose(micro[:, :, 4], np.log(rv[:, None] / 0.18), atol=0.002)
    ):
        raise ValueError(f"Invalid or inconsistent liquidity values: {path.name}")
    arrays = dict(
        ts=stamps[:stop],
        micro=micro,
        rv=rv,
        spread=spread,
        active=mask[:stop],
        asset=np.full(stop, ASSETS.index(asset), dtype="i8"),
    )
    return arrays, dict(
        shard=path.name, retained=stop, excluded=n - stop, sha256=digest.hexdigest()
    )


def load_data(root: Path, device: torch.device) -> tuple[dict[str, Pool], dict[str, Any]]:
    rows = []
    provenance = []
    for asset in ASSETS:
        for month in range(8, 12):
            arrays, receipt = _month(root / f"{asset.lower()}_2024_{month:02}", asset, month)
            rows.append(arrays)
            provenance.append(receipt)
    data = {k: torch.from_numpy(np.concatenate([row[k] for row in rows])) for k in rows[0]}
    n = len(data["ts"])
    # The shared HAR helper expects eight input slots. Its final two outputs
    # are exactly zero. The actual online and EMA encoders see only six inputs.
    pool = Pool(
        surfaces=torch.zeros(n, 1, 1, 1),
        observed_mask=torch.zeros(n, 1, 1),
        micro=torch.nn.functional.pad(data["micro"], (0, 2)),
        spot_vol=data["rv"],
        spreads=data["spread"],
        valid_bar_mask=data["active"],
        bar_timestamps_ms=data["ts"],
        segment_ids=data["asset"],
        bar_asset_ids=data["asset"],
        asset_names=ASSETS,
        context_steps=CONTEXT,
        horizons=HORIZONS,
        mask_ratio=0.0,
        bar_minutes=5,
        bars_per_year=19656,
        trading_bars_per_day=78,
        device=device,
    )
    if torch.count_nonzero(pool.har_features_all[:, -2:]):
        raise ValueError("Unexpected gamma features")
    splits = pool.build_purged_walkforward_splits(
        val_fraction=0.15, test_fraction=0.10, purge_bars=96
    )
    for left, right in (("train", "val"), ("val", "test")):
        last = splits[left].valid_origin_indices_cpu + pool.window_len - 1
        first = splits[right].valid_origin_indices_cpu
        if data["ts"][last].max() >= data["ts"][first].min():
            raise ValueError("Horizon crosses a partition boundary")
    return splits, dict(
        inputs=provenance,
        split_origins={k: v.valid_origins for k, v in splits.items()},
        channels=[0, 1, 2, 3, 4, 5],
        horizons_in_trading_bars=list(HORIZONS),
    )


class _NoSurface(torch.nn.Module):
    """Neutral placeholders for the shared forward API. Every label is masked."""

    def forward(self, z: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        return z.new_ones((*z.shape[:-1], 1, 1)), {"rho": z.new_zeros(z.shape[:-1])}


def make_model(preset: str, reg: str) -> NAVLAWJEPA:
    cfg = replace(
        MODEL_PRESETS[preset],
        modality_mode="micro_only",
        micro_channels=6,
        regularizer=reg,
        transition_loss="ou_gmm",
        polar_weight=0.0 if reg == "none" else 0.05,
        surface_recon_weight=0.0,
        use_surface_anchor=False,
        use_har_context=True,
    )
    model = NAVLAWJEPA(cfg)
    # These branches are inactive in micro_only. Remove the unused parameters
    # from checkpoints and the optimizer. Surface labels have an empty mask.
    model.online_encoder.surface_encoder = torch.nn.Identity()
    model.target_encoder.surface_encoder = torch.nn.Identity()
    model.surface_head = _NoSurface()
    return model


def _batch(pool: Pool, origins: Tensor) -> dict[str, Tensor]:
    idx = origins[:, None] + pool.ctx_offsets
    future = origins[:, None] + pool.fut_offsets
    now = idx[:, -1]
    target = torch.stack(
        [torch.log(x[future] / x[now, None]) for x in (pool.spot_vol, pool.spreads)], -1
    )
    return dict(
        context_micro=pool.micro[idx][..., :6],
        future_micro=pool.micro[future][..., :6],
        context_surface=pool.surfaces[idx],
        future_surface=pool.surfaces[future],
        context_har=pool.har_features_all[now],
        future_liquidity_targets=target,
    )


@torch.no_grad()
def predict(model: NAVLAWJEPA, pool: Pool, bs: int, diagnostics: bool = False) -> dict[str, Tensor]:
    model.eval()
    out: dict[str, list[Tensor]] = {"prediction": [], "target": []}
    for o in pool.valid_origin_indices.split(bs):
        b = _batch(pool, o)
        # Forecasts are produced before the optional future-encoder diagnostic.
        y = model.predict_causal(
            b["context_surface"], b["context_micro"], context_har=b["context_har"]
        )
        out["prediction"].append(y["liquidity_pred"].cpu())
        out["target"].append(b["future_liquidity_targets"].cpu())
        if diagnostics:
            z = y["z_ctx"]
            future = model.encode_targets(b["future_surface"][:, -1:], b["future_micro"][:, -1:])
            out.setdefault("z_ctx", []).append(z.cpu())
            out.setdefault("radius", []).append(z.norm(dim=-1).cpu())
            out.setdefault("innovation", []).append((future[:, 0] - z).cpu())
    return {k: torch.cat(v).double() for k, v in out.items()}


def scores(
    prediction: Tensor,
    target: Tensor,
    z_ctx: Tensor | None = None,
    radius: Tensor | None = None,
    innovation: Tensor | None = None,
) -> dict[str, Any]:
    if not all(torch.isfinite(x).all() for x in (prediction, target)):
        raise ValueError("Nonfinite forecasts or labels")
    sq = (prediction - target).square()
    row: dict[str, Any] = {"windows": len(target), "mse": float(sq.mean())}
    for i, channel in enumerate(("rv", "spread")):
        y = target[..., i]
        ss = float((y - y.mean()).square().sum())
        row[channel + "_r2"] = 1 - float(sq[..., i].sum()) / ss if ss > 0 else None
        row[channel + "_rmse"] = float(sq[..., i].mean().sqrt())
        row[channel + "_rmse_by_horizon"] = dict(
            zip(map(str, HORIZONS), sq[..., i].mean(0).sqrt().tolist(), strict=True)
        )
    signed = target.mean((1, 2))
    row["tail_auroc"] = binary_auroc(
        prediction.mean((1, 2)).numpy(), (signed >= signed.quantile(0.9)).numpy()
    )
    if z_ctx is not None:
        sv_z = torch.linalg.svdvals(z_ctx - z_ctx.mean(0))
        prob_z = sv_z / sv_z.sum().clamp_min(1e-12)
        row["repr_rank"] = (
            float((-torch.special.xlogy(prob_z, prob_z).sum()).exp()) if sv_z.sum() > 0 else 0.0
        )
        row["mean_r"] = float(z_ctx.norm(dim=-1).mean().item())
        mean_sq_norm = float(z_ctx.square().sum(dim=-1).mean().item())
        mean_vec_sq = float(z_ctx.mean(dim=0).square().sum().item())
        row["eta_mu"] = mean_vec_sq / max(mean_sq_norm, 1e-12)
    if radius is not None and innovation is not None:
        row["stress_rho"] = spearman_rank_corr(radius.numpy(), target.abs().mean((1, 2)).numpy())
        sv = torch.linalg.svdvals(innovation - innovation.mean(0))
        prob = sv / sv.sum().clamp_min(1e-12)
        row["innovation_rank"] = (
            float((-torch.special.xlogy(prob, prob).sum()).exp()) if sv.sum() > 0 else 0.0
        )
    return row


def report(pool: Pool, values: dict[str, Tensor]) -> dict[str, Any]:
    ids = pool.bar_asset_ids_cpu[pool.valid_origin_indices_cpu]
    return {
        "pooled": scores(**values),
        **{
            name: scores(**{k: v[ids == i] for k, v in values.items()})
            for i, name in enumerate(ASSETS)
        },
    }


def baselines(splits: dict[str, Pool]) -> dict[str, Any]:
    def xy(p: Pool) -> tuple[Tensor, Tensor]:
        b = _batch(p, p.valid_origin_indices)
        return b["context_har"][:, :10].cpu().double(), b["future_liquidity_targets"].cpu().double()

    x, y = xy(splits["train"])
    test = splits["test"]
    xt, yt = xy(test)
    coef = torch.linalg.lstsq(x, y.flatten(1), driver="gelsd").solution
    return {
        name: report(test, dict(prediction=p, target=yt))
        for name, p in [
            ("persistence", torch.zeros_like(yt)),
            ("har_ols", (xt @ coef).reshape_as(yt)),
        ]
    }


def fit(
    splits: dict[str, Pool],
    folder: Path,
    run_id: str,
    reg: str,
    seed: int,
    preset: str,
    steps: int,
    bs: int,
) -> dict[str, Any]:
    train = splits["train"]
    device = train.device
    cuda = device.type == "cuda"
    use_bf16 = cuda and torch.cuda.is_bf16_supported()
    if cuda:
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed + 77)
    model = make_model(preset, reg).to(device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    try:
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=3e-4,
            weight_decay=0.01,
            fused=cuda,
        )
    except Exception:
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=3e-4,
            weight_decay=0.01,
            fused=False,
        )
    config = dict(run_id=run_id, seed=seed, model=asdict(model.config))
    folder.mkdir(parents=True, exist_ok=True)
    resume, best = folder / "progress.pt", folder / "best.pt"

    def restore(path: Path) -> dict[str, Any]:
        if not path.with_suffix(".receipt.json").exists():
            raise ValueError(f"Missing checkpoint digest: {path}")
        return load_verified_checkpoint(
            path,
            model=model,
            optimizer=optimizer,
            expected_cfg=config,
            device=device,
            sample_gen=gen,
        )

    start, minimum = 0, math.inf
    if resume.exists():
        state = restore(resume)
        start, minimum = state["next_step"], state["best_loss"]
        if not best.exists():
            raise ValueError("Missing validation-selected checkpoint")
    run_model: torch.nn.Module = model
    compiled_active = False
    can_compile = (
        cuda and hasattr(torch, "compile") and torch.cuda.get_device_capability(device)[0] >= 8
    )
    if can_compile:
        try:
            run_model = torch.compile(model)  # type: ignore[assignment]
            compiled_active = True
        except Exception:
            run_model = model
            compiled_active = False
    since = time.monotonic()
    warmup = max(1, steps // 10)
    for step in range(start, steps):
        model.train()
        progress = max(0.0, (step - warmup) / max(1, steps - warmup))
        factor = (
            (step + 1) / warmup
            if step < warmup
            else 0.05 + 0.475 * (1 + math.cos(math.pi * progress))
        )
        optimizer.param_groups[0]["lr"] = 3e-4 * factor
        idx = torch.randint(train.valid_origins, (bs,), device=device, generator=gen)
        optimizer.zero_grad(set_to_none=True)
        batch_in = _batch(train, train.valid_origin_indices[idx])
        try:
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                loss = run_model(**batch_in)["loss"]
        except Exception as exc:
            if not compiled_active or step != start or isinstance(exc, torch.OutOfMemoryError):
                raise
            if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "reset"):
                torch._dynamo.reset()
            run_model = model
            compiled_active = False
            print(f"torch.compile fallback to eager at step {step}: {exc!r}", flush=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                loss = run_model(**batch_in)["loss"]
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        loss_v, grad_v = torch.stack((loss.detach().float(), grad_norm.detach().float())).tolist()
        if not (math.isfinite(loss_v) and math.isfinite(grad_v)):
            raise FloatingPointError(f"Nonfinite loss or gradient at step {step}")
        optimizer.step()
        model.update_ema(step=step)
        if (step + 1) % 100 == 0 or step + 1 == steps:
            val = predict(model, splits["val"], bs)
            mse = float((val["prediction"] - val["target"]).square().mean())
            if not math.isfinite(mse):
                raise FloatingPointError("Nonfinite validation MSE")
            improved = mse < minimum
            minimum = min(mse, minimum)
            for path in [best, resume] if improved else [resume]:
                save_atomic_checkpoint(
                    path,
                    model=model,
                    optimizer=optimizer,
                    cfg=config,
                    next_step=step + 1,
                    best_loss=minimum,
                    elapsed_seconds=time.monotonic() - since,
                    sample_gen=gen,
                    status="completed" if step + 1 == steps else "in_progress",
                )
            print(
                f"{reg} seed {seed} step {step + 1}/{steps}  validation MSE {mse:.6f}", flush=True
            )
    chosen = restore(best)
    result = dict(
        regularizer=reg,
        seed=seed,
        best_step=chosen["next_step"],
        validation_mse=chosen["best_loss"],
        metrics=report(splits["test"], predict(model, splits["test"], bs, True)),
    )
    if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "reset"):
        torch._dynamo.reset()
    if cuda:
        torch.cuda.empty_cache()
    return result


def run(root: Path, out: Path, mode: str, device: torch.device) -> dict[str, Any]:
    if mode not in {"check", "smoke", "train"}:
        raise ValueError(f"Unknown experiment mode {mode}")
    if out.resolve().is_relative_to(root.resolve()):
        raise ValueError("Outputs must be outside the source shards")
    splits, provenance = load_data(root, device)
    print(json.dumps(provenance["split_origins"]), flush=True)
    if mode == "check":
        return dict(data=provenance)
    preset, steps, bs = ("tiny", 2, 32) if mode == "smoke" else ("base_8m", 1000, 512)
    script = Path(__file__).resolve()
    source = hashlib.sha256()
    for path in [script, *sorted((script.parents[1] / "src" / "fin_jepa").rglob("*.py"))]:
        source.update(path.read_text(encoding="utf-8").encode())
    spec = dict(
        study=STUDY,
        mode=mode,
        data=provenance,
        source_sha256=source.hexdigest(),
        preset=preset,
        steps=steps,
        batch_size=bs,
        seeds=list(SEEDS),
        regularizers=list(REGS),
    )
    run_id = config_sha256(spec)
    dest = out / mode / run_id[:16]
    baseline = baselines(splits)
    print("Output", dest, flush=True)
    dest.mkdir(parents=True, exist_ok=True)
    atomic_write_json(dest / "study.json", spec)
    fits = []
    for seed in SEEDS:
        for reg in REGS:
            directory = dest / f"{reg}_{seed}"
            result = directory / "metrics.json"
            if result.exists():
                row = json.loads(result.read_text(encoding="utf-8"))
                if (row["run_id"], row["regularizer"], row["seed"]) != (run_id, reg, seed):
                    raise ValueError("Result identity mismatch")
            else:
                row = fit(splits, directory, run_id, reg, seed, preset, steps, bs)
                row["run_id"] = run_id
                json.dumps(row, allow_nan=False)
                atomic_write_json(result, row)
            fits.append(row)
    summary = {}
    for reg in REGS:
        rows = [f["metrics"]["pooled"] for f in fits if f["regularizer"] == reg]
        summary[reg] = {}
        for key in (
            "mse",
            "rv_r2",
            "spread_r2",
            "tail_auroc",
            "repr_rank",
            "innovation_rank",
            "mean_r",
            "eta_mu",
            "stress_rho",
        ):
            values = [row[key] for row in rows]
            if any(v is None for v in values):
                summary[reg][key] = None
            else:
                summary[reg][key] = {
                    "mean": float(np.mean(values)),
                    "sample_sd": float(np.std(values, ddof=1)),
                }
    output = dict(spec=spec, run_id=run_id, fits=fits, baselines=baseline, summary=summary)
    json.dumps(output, allow_nan=False)
    atomic_write_json(dest / "results.json", output)
    print("Saved", dest / "results.json", flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("check", "smoke", "train"), default="check")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    info = run(
        args.shards,
        args.output,
        args.mode,
        torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu"),
    )
    print(json.dumps(info.get("summary", info.get("data", {})), indent=2))
