"""Unified paper benchmark CLI: evaluates all NAVL-AW-JEPA checkpoints + external baselines.

Automatically:
1. Builds the EXACT purged walk-forward Train / Val / Test splits on compiled shards (or synthetic);
2. Fits 5 zero-GPU classical / tabular baselines strictly on the purged Train split:
   - Sticky-Strike Persistence (exact carry-forward + strike interpolation, 0 params)
   - Authentic Multi-Scale Corsi HAR-RV (5m / 1h / 1d / 1w) + AR(1) Linear Surface
   - Cont & da Fonseca Factor PCA + Horizon VAR(1)
   - Point-in-Time Hard-Valid Calibrated Gatheral-Jacquier SSVI (0.00% arb) + AR(1)
   - LightGBM Tabular GBDT (56 causal HAR + masked PCA/GEX/micro features, early-stopped)
3. Auto-discovers & SHA-256 verifies all checkpoints from ``--checkpoints-dir`` (optionally
   filtered via ``--only-subdirs``), safely skipping any stale/incompatible legacy checkpoint
   instead of crashing;
4. Scores EVERY model on the EXACT same chronological Test windows & masks across all 4 tasks
   including per-horizon (5m/20m/75m/5h) and true Delta-Vega OTM hedging;
5. Runs 10,000-replicate C++20 moving-block bootstrap (block_len=15) + Holm-Bonferroni;
6. Emits ``paper_results.json``, ``paper_tables.md``, and ``paper_tables.tex``.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import glob
import json
import sys
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch import nn

from fin_jepa.data.memmap_store import GPUResidentVolLiquidityBatcher
from fin_jepa.data.synthetic import SyntheticVolLiquidityDataset
from fin_jepa.eval.benchmark import (
    BenchmarkMetrics,
    EvaluationBundle,
    aggregate_multiseed_bundles,
    compare_against_primary,
    evaluate_model_on_batcher,
    format_benchmark_latex,
    format_benchmark_markdown,
)
from fin_jepa.models.baselines import (
    CalibratedSSVIBaseline,
    HARRVLinearSurfaceBaseline,
    LightGBMTabularBaseline,
    PCASurfaceVARBaseline,
    StickyStrikePersistenceBaseline,
    SupervisedSameBackboneBaseline,
    SupervisedTransformerBaseline,
    TransformerBaselineConfig,
    UnconstrainedMLPJEPA,
)
from fin_jepa.models.encoders import SURFACE_PLANS, configure_surfaces
from fin_jepa.models.navl_aw_jepa import NAVLAWJEPA, ModelConfig
from fin_jepa.runtime.checkpointing import CHECKPOINT_SCHEMA, CheckpointDigestMismatchError
from fin_jepa.runtime.resilient_io import atomic_write_json, sha256_file
from fin_jepa.surface.no_arbitrage import SurfaceGrid


def _configure_safe_stdout() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        with contextlib.suppress(Exception):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _resolve_shard_dirs(memmap_dir: str | None, memmap_dirs: list[str] | None) -> list[Path]:
    raw_inputs: list[str] = []
    if memmap_dir:
        raw_inputs.append(memmap_dir)
    if memmap_dirs:
        raw_inputs.extend(memmap_dirs)
    if not raw_inputs:
        return []
    found: list[Path] = []
    seen: set[Path] = set()
    for spec in raw_inputs:
        matches = glob.glob(spec) if any(ch in spec for ch in "*?[]") else [spec]
        for m in sorted(matches):
            p = Path(m)
            if (p / "manifest.json").exists():
                rp = p.resolve()
                if rp not in seen:
                    seen.add(rp)
                    found.append(rp)
            elif p.is_dir():
                for sub in sorted(p.iterdir()):
                    if sub.is_dir() and (sub / "manifest.json").exists():
                        rp = sub.resolve()
                        if rp not in seen:
                            seen.add(rp)
                            found.append(rp)
    if not found:
        raise FileNotFoundError(f"No compiled memmap shards (manifest.json) found in {raw_inputs}.")
    return found


def _build_synthetic_batcher(
    *,
    n_steps: int,
    context_steps: int,
    horizons: tuple[int, ...],
    sub_steps: int,
    mask_ratio: float,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> GPUResidentVolLiquidityBatcher:
    ds = SyntheticVolLiquidityDataset(
        num_samples=n_steps,
        context_steps=context_steps,
        horizons=horizons,
        sub_steps=sub_steps,
        seed=seed,
    )
    gen = torch.Generator().manual_seed(seed + 999)
    total_t = n_steps + context_steps + max(horizons) + 2
    surfaces = torch.stack([ds._build_surface_step(t, gen) for t in range(total_t)], dim=0)
    micro = torch.stack([ds._build_micro_step(t, gen) for t in range(total_t)], dim=0)
    obs_mask = torch.ones((total_t, ds.grid.n_k, ds.grid.n_tau), dtype=torch.float32)
    return GPUResidentVolLiquidityBatcher(
        surfaces=surfaces,
        observed_mask=obs_mask,
        micro=micro,
        spot_vol=ds.spot_vol[:total_t],
        spreads=ds.spread_series[:total_t],
        context_steps=context_steps,
        horizons=horizons,
        mask_ratio=mask_ratio,
        device=device,
        dtype=dtype,
    )


def _discover_checkpoints(
    checkpoints_dirs: list[str] | None,
    explicit_checkpoints: list[str] | None,
    *,
    prefer_final: bool = False,
    only_subdirs: list[str] | None = None,
) -> list[tuple[str, Path]]:
    """Discover checkpoints per run stem (.best.pt default; .resume.pt if prefer_final)."""
    found: dict[str, Path] = {}
    allowed_dirs = set(only_subdirs) if only_subdirs else None
    patterns = (
        ("**/*.resume.pt", "**/*.best.pt") if prefer_final else ("**/*.best.pt", "**/*.resume.pt")
    )
    if checkpoints_dirs:
        for d_str in checkpoints_dirs:
            root = Path(d_str)
            if not root.exists():
                continue
            for pattern in patterns:
                for ckpt in sorted(root.glob(pattern)):
                    parent_prefix = (
                        ckpt.parent.name if ckpt.parent.resolve() != root.resolve() else ""
                    )
                    if allowed_dirs is not None and parent_prefix not in allowed_dirs:
                        continue
                    stem = ckpt.name.replace(".best.pt", "").replace(".resume.pt", "")
                    label = f"{parent_prefix}/{stem}" if parent_prefix else stem
                    if label not in found:
                        found[label] = ckpt.resolve()

    if explicit_checkpoints:
        for p_str in explicit_checkpoints:
            ckpt = Path(p_str).resolve()
            if not ckpt.exists():
                raise FileNotFoundError(f"Explicit checkpoint not found: {ckpt}")
            stem = ckpt.name.replace(".best.pt", "").replace(".resume.pt", "").replace(".pt", "")
            found[stem] = ckpt

    return list(found.items())


def _construct_model_from_checkpoint(
    ckpt_path: Path,
    *,
    device: torch.device,
) -> tuple[nn.Module, str, dict[str, Any]]:
    """Verify SHA-256 sidecar (if present) and reconstruct exact model class from checkpoint."""
    receipt_path = ckpt_path.with_suffix(".receipt.json")
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        actual_sha = sha256_file(ckpt_path)
        if actual_sha != receipt.get("checkpoint_sha256"):
            raise CheckpointDigestMismatchError(
                f"Checkpoint {ckpt_path} failed SHA-256 receipt check."
            )

    payload: dict[str, Any] = torch.load(ckpt_path, map_location=device, weights_only=False)
    if payload.get("schema_version") != CHECKPOINT_SCHEMA:
        raise ValueError("Legacy checkpoint. Retrain on corrected shards before evaluation.")
    raw_cfg: dict[str, Any] = dict(payload.get("config") or {})
    baseline_kind = raw_cfg.get("baseline_kind")

    if baseline_kind in {"transformer", "transformer_ssvi"}:
        allowed = {f.name for f in fields(TransformerBaselineConfig)}
        t_kwargs = {k: v for k, v in raw_cfg.items() if k in allowed}
        model: nn.Module = SupervisedTransformerBaseline(TransformerBaselineConfig(**t_kwargs)).to(
            device
        )
        family = "baseline_dl"
    elif baseline_kind == "supervised_same_backbone":
        allowed = {f.name for f in fields(ModelConfig)}
        m_kwargs = {k: v for k, v in raw_cfg.items() if k in allowed}
        if "horizons" in m_kwargs and isinstance(m_kwargs["horizons"], list):
            m_kwargs["horizons"] = tuple(float(h) for h in m_kwargs["horizons"])
        model = SupervisedSameBackboneBaseline(ModelConfig(**m_kwargs)).to(device)
        family = "ablation"
    elif baseline_kind == "unconstrained_mlp_jepa":
        allowed = {f.name for f in fields(ModelConfig)}
        m_kwargs = {k: v for k, v in raw_cfg.items() if k in allowed}
        if "horizons" in m_kwargs and isinstance(m_kwargs["horizons"], list):
            m_kwargs["horizons"] = tuple(float(h) for h in m_kwargs["horizons"])
        model = UnconstrainedMLPJEPA(ModelConfig(**m_kwargs)).to(device)
        family = "ablation"
    else:
        allowed = {f.name for f in fields(ModelConfig)}
        m_kwargs = {k: v for k, v in raw_cfg.items() if k in allowed}
        if "horizons" in m_kwargs and isinstance(m_kwargs["horizons"], list):
            m_kwargs["horizons"] = tuple(float(h) for h in m_kwargs["horizons"])
        m_cfg = ModelConfig(**m_kwargs)
        model = NAVLAWJEPA(m_cfg).to(device)
        is_primary_like = (
            m_cfg.regularizer in {"polar_reg", "polar_reg_32"}
            and m_cfg.transition_loss == "ou_gmm"
            and m_cfg.modality_mode == "multimodal"
        )
        family = "navl_aw_jepa" if is_primary_like else "ablation"

    state_dict = payload["model_state_dict"]
    if any(k.startswith("_orig_mod.") for k in state_dict):
        state_dict = {k.removeprefix("_orig_mod."): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict)
    model.eval()
    return model, family, raw_cfg


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    _configure_safe_stdout()
    raw_cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    resident_dtype = torch.bfloat16 if use_bf16 else torch.float32
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    ctx_steps = int(raw_cfg["model"]["context_steps"])
    horizons = tuple(int(h) for h in raw_cfg["model"]["horizons"])
    mask_ratio = float(raw_cfg["surface"]["mask_ratio"])
    grid = SurfaceGrid(
        n_k=int(raw_cfg["surface"]["n_k"]),
        n_tau=int(raw_cfg["surface"]["n_tau"]),
        k_min=float(raw_cfg["surface"]["k_min"]),
        k_max=float(raw_cfg["surface"]["k_max"]),
        tau_days=tuple(float(t) for t in raw_cfg["surface"]["tau_days"]),
    )

    shard_dirs = _resolve_shard_dirs(args.memmap_dir, args.memmap_dirs)
    if shard_dirs:
        full_batcher = GPUResidentVolLiquidityBatcher.from_memmaps(
            shard_dirs,
            context_steps=ctx_steps,
            horizons=horizons,
            mask_ratio=mask_ratio,
            device=device,
            dtype=resident_dtype,
            verify_checksums=True,
        )
    else:
        full_batcher = _build_synthetic_batcher(
            n_steps=args.synthetic_steps,
            context_steps=ctx_steps,
            horizons=horizons,
            sub_steps=int(raw_cfg["microstructure"]["sub_steps"]),
            mask_ratio=mask_ratio,
            seed=args.seed,
            device=device,
            dtype=resident_dtype,
        )

    splits = full_batcher.build_purged_walkforward_splits(
        val_fraction=float(args.val_fraction),
        test_fraction=float(args.test_fraction),
        purge_bars=int(args.purge_bars),
    )
    train_batcher = splits["train"]
    req_split = str(getattr(args, "eval_split", "auto"))
    if req_split == "val":
        if "val" not in splits:
            raise ValueError("--eval-split val requested, but val_fraction <= 0 gave no val split.")
        eval_split_name = "val"
    elif req_split == "test":
        if "test" not in splits:
            raise ValueError(
                "--eval-split test requested, but test_fraction <= 0 gave no test split."
            )
        eval_split_name = "test"
    else:
        eval_split_name = "test" if "test" in splits else ("val" if "val" in splits else "train")
    eval_batcher = splits[eval_split_name]

    bundles: list[EvaluationBundle] = []
    skipped_checkpoints: list[dict[str, str]] = []
    asset_batchers: dict[str, GPUResidentVolLiquidityBatcher] = {}
    if len(eval_batcher.asset_names) > 1:
        for a_name in eval_batcher.asset_names:
            sub_b = eval_batcher.filter_by_asset(a_name)
            if sub_b is not None and sub_b.valid_origins >= 8:
                asset_batchers[a_name] = sub_b
    per_asset_metrics: dict[str, list[BenchmarkMetrics]] = {k: [] for k in asset_batchers}

    def _eval_per_asset(mod: nn.Module, name: str, fam: str, *, bf16_flag: bool) -> None:
        for a_name, a_batcher in asset_batchers.items():
            ab = evaluate_model_on_batcher(
                mod,
                a_batcher,
                name=name,
                family=fam,
                grid=grid,
                batch_size=int(args.batch_size),
                max_eval_windows=min(int(args.max_eval_windows), 1024),
                max_hedge_paths=min(int(args.max_hedge_paths), 64),
                hedge_episode_len=int(args.hedge_episode_len),
                hedge_step_stride=int(args.hedge_step_stride),
                eval_seed=int(args.eval_seed),
                use_bf16=bf16_flag,
            )
            per_asset_metrics[a_name].append(ab.metrics)

    # 1. Evaluate discovered neural checkpoints (skipping stale/incompatible legacy files safely)
    ckpts = _discover_checkpoints(
        args.checkpoints_dir,
        args.checkpoint,
        prefer_final=bool(args.prefer_final),
        only_subdirs=args.only_subdirs,
    )
    if args.strict_paper:
        if eval_split_name != "test" or not args.only_subdirs or not args.primary_name:
            raise ValueError("Paper evaluation requires test origins, job IDs and a named primary")
        suffix = ".resume.pt" if args.prefer_final else ".best.pt"
        if any(not path.name.endswith(suffix) for _, path in ckpts):
            raise ValueError(f"Checkpoint selection fallback detected, expected {suffix}")
        if not ckpts or not all(path.with_suffix(".receipt.json").is_file() for _, path in ckpts):
            raise ValueError("Paper checkpoints and SHA-256 receipts are required")
    for label, ckpt_path in ckpts:
        try:
            model, family, _ = _construct_model_from_checkpoint(ckpt_path, device=device)
            configure_surfaces(model, args.surface_plan)
        except Exception as exc:
            warn_row = {
                "event": "checkpoint_skipped",
                "label": label,
                "path": str(ckpt_path),
                "error": repr(exc),
            }
            skipped_checkpoints.append(warn_row)
            print(json.dumps(warn_row), flush=True)
            continue

        bundle = evaluate_model_on_batcher(
            model,
            eval_batcher,
            name=label,
            family=family,
            grid=grid,
            batch_size=int(args.batch_size),
            max_eval_windows=int(args.max_eval_windows),
            max_hedge_paths=int(args.max_hedge_paths),
            hedge_episode_len=int(args.hedge_episode_len),
            hedge_step_stride=int(args.hedge_step_stride),
            eval_seed=int(args.eval_seed),
            use_bf16=use_bf16,
            train_batcher=train_batcher,
        )
        bundles.append(bundle)
        if asset_batchers:
            _eval_per_asset(model, label, family, bf16_flag=use_bf16)
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(
            json.dumps(
                {
                    "event": "evaluated",
                    "name": label,
                    "family": family,
                    "iv_rmse_pct": round(bundle.metrics.iv_rmse_pct, 4),
                    "cal_arb_pct": round(bundle.metrics.cal_arb_pct, 3),
                    "bfly_arb_pct": round(bundle.metrics.bfly_arb_pct, 3),
                    "tail_stress_auroc": round(bundle.metrics.tail_stress_auroc, 4),
                    "hedge_pnl_rmse": round(bundle.metrics.hedge_pnl_rmse, 4),
                    "repr_rank": (
                        round(bundle.metrics.repr_rank, 2)
                        if bundle.metrics.repr_rank is not None
                        else None
                    ),
                    "innovation_rank": (
                        round(bundle.metrics.innovation_rank, 2)
                        if bundle.metrics.innovation_rank is not None
                        else None
                    ),
                    "eta_mu": (
                        round(bundle.metrics.eta_mu, 3)
                        if bundle.metrics.eta_mu is not None
                        else None
                    ),
                    "z_probe_rv_r2": (
                        round(bundle.metrics.z_probe_rv_r2, 4)
                        if bundle.metrics.z_probe_rv_r2 is not None
                        else None
                    ),
                }
            ),
            flush=True,
        )

    # 2. Evaluate 5 zero-GPU classical & tabular GBDT baselines (fitted strictly on purged Train!)
    if not args.skip_classical_baselines:
        fit_samples = min(int(args.har_fit_samples), max(64, train_batcher.valid_origins))
        gbdt_fit_samples = min(int(args.gbdt_fit_samples), max(64, train_batcher.valid_origins))
        classical_specs: list[tuple[str, str, nn.Module]] = [
            (
                "sticky_strike_persistence",
                "baseline_floor",
                StickyStrikePersistenceBaseline(n_horizons=len(horizons), grid=grid).to(device),
            ),
            (
                "har_rv_ar1_linear",
                "baseline_econ",
                HARRVLinearSurfaceBaseline(n_horizons=len(horizons), grid=grid)
                .to(device)
                .fit_from_batcher(train_batcher, num_samples=fit_samples, seed=int(args.seed)),
            ),
            (
                "pca_factor_var",
                "baseline_econ",
                PCASurfaceVARBaseline(n_horizons=len(horizons), grid=grid)
                .to(device)
                .fit_from_batcher(train_batcher, num_samples=fit_samples, seed=int(args.seed)),
            ),
            (
                "calibrated_ssvi_ar1",
                "baseline_quant",
                CalibratedSSVIBaseline(n_horizons=len(horizons), grid=grid)
                .to(device)
                .fit_from_batcher(train_batcher, num_samples=fit_samples, seed=int(args.seed)),
            ),
            (
                "gbdt_lightgbm_har_pca",
                "baseline_tabular",
                LightGBMTabularBaseline(n_horizons=len(horizons), grid=grid)
                .to(device)
                .fit_from_batcher(train_batcher, num_samples=gbdt_fit_samples, seed=int(args.seed)),
            ),
        ]
        for c_name, c_fam, c_mod in classical_specs:
            b_cls = evaluate_model_on_batcher(
                c_mod,
                eval_batcher,
                name=c_name,
                family=c_fam,
                grid=grid,
                batch_size=int(args.batch_size),
                max_eval_windows=int(args.max_eval_windows),
                max_hedge_paths=int(args.max_hedge_paths),
                hedge_episode_len=int(args.hedge_episode_len),
                hedge_step_stride=int(args.hedge_step_stride),
                eval_seed=int(args.eval_seed),
                use_bf16=False,
            )
            bundles.append(b_cls)
            if asset_batchers:
                _eval_per_asset(c_mod, c_name, c_fam, bf16_flag=False)
            extra_info: dict[str, Any] = {}
            if isinstance(c_mod, LightGBMTabularBaseline):
                extra_info["total_tree_leaves"] = c_mod.total_tree_leaves
            print(
                json.dumps(
                    {
                        "event": "evaluated",
                        "name": c_name,
                        "family": c_fam,
                        "iv_rmse_pct": round(b_cls.metrics.iv_rmse_pct, 4),
                        "cal_arb_pct": round(b_cls.metrics.cal_arb_pct, 3),
                        "bfly_arb_pct": round(b_cls.metrics.bfly_arb_pct, 3),
                        "tail_stress_auroc": round(b_cls.metrics.tail_stress_auroc, 4),
                        "hedge_pnl_rmse": round(b_cls.metrics.hedge_pnl_rmse, 4),
                        **extra_info,
                    }
                ),
                flush=True,
            )
            del c_mod
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if args.only_subdirs:
        evaluated = [b.metrics.name.partition("/")[0] for b in bundles]
        missing = [name for name in args.only_subdirs if evaluated.count(name) != 1]
        if missing:
            raise RuntimeError(f"Expected exactly one usable checkpoint for each job: {missing}")
    if ckpts and not any(
        b.metrics.family in {"navl_aw_jepa", "ablation", "baseline_dl"} for b in bundles
    ):
        raise RuntimeError("No compatible neural checkpoints. Retrain on corrected data.")

    if not bundles:
        raise RuntimeError("No models evaluated. Provide --checkpoints-dir or classical baselines.")

    primary_bundle: EvaluationBundle | None = None
    if args.primary_name:
        for b in bundles:
            if args.primary_name in b.metrics.name:
                primary_bundle = b
                break
        if primary_bundle is None:
            raise ValueError(f"Requested primary checkpoint was not evaluated: {args.primary_name}")
    if primary_bundle is None:
        for b in bundles:
            if b.metrics.family == "navl_aw_jepa":
                primary_bundle = b
                break
    if primary_bundle is None:
        primary_bundle = bundles[0]

    comparisons = compare_against_primary(
        primary_bundle,
        bundles,
        block_len=int(args.block_len),
        n_replicates=int(args.bootstrap_reps),
        n_folds=int(args.bootstrap_folds),
        seed=int(args.seed),
    )

    if args.strict_paper:
        if skipped_checkpoints or len(bundles) != len(args.only_subdirs) + 5:
            raise RuntimeError("Incomplete paper evaluation")
        for b in bundles:
            m = b.metrics
            json.dumps(m.to_dict(), allow_nan=False)
            if not m.hedge_paths or not np.isfinite(b.window_iv_sq_err).any():
                raise RuntimeError(f"No valid hedge paths or observed IV targets for {m.name}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    multiseed_summary = aggregate_multiseed_bundles(bundles)
    md_text = format_benchmark_markdown(
        bundles, comparisons, per_asset_metrics=per_asset_metrics or None
    )
    if eval_split_name != "test":
        md_text = (
            f"> **Evaluation split:** `{eval_split_name}` "
            f"(exploratory — held-out test split untouched)\n\n{md_text}"
        )
    tex_text = format_benchmark_latex(
        bundles, comparisons, per_asset_metrics=per_asset_metrics or None
    )
    (out_dir / "paper_tables.md").write_text(md_text, encoding="utf-8")
    (out_dir / "paper_tables.tex").write_text(tex_text, encoding="utf-8")

    payload: dict[str, Any] = {
        "eval_split": eval_split_name,
        "split_origins": {k: v.valid_origins for k, v in splits.items()},
        "assets": list(eval_batcher.asset_names),
        "bars_per_year": float(eval_batcher.bars_per_year),
        "trading_bars_per_day": int(eval_batcher.trading_bars_per_day),
        "shard_count": len(shard_dirs),
        "primary_name": primary_bundle.metrics.name,
        "bootstrap_scope": "paired observations conditional on the named fitted checkpoints",
        "checkpoint_schema": CHECKPOINT_SCHEMA,
        "checkpoint_selection": "prefer_final" if args.prefer_final else "prefer_best",
        "bootstrap_reps": int(args.bootstrap_reps),
        "block_len": int(args.block_len),
        "hedge_inference": (
            "conditional"
            if any(c.metric == "hedge_sq_pnl" for c in comparisons)
            else "descriptive only (too few episodes or no paired comparator)"
        ),
        "skipped_checkpoints": skipped_checkpoints,
        "models": [b.metrics.to_dict() for b in bundles],
        "multiseed_summary": multiseed_summary,
        "per_asset": {
            a_name: [m.to_dict() for m in m_list] for a_name, m_list in per_asset_metrics.items()
        },
        "bootstrap_comparisons": [c.to_dict() for c in comparisons],
    }
    atomic_write_json(out_dir / "paper_results.json", payload)
    print(md_text, flush=True)
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unified 4-task paper benchmark + C++20 moving-block bootstrap evaluator"
    )
    parser.add_argument("--config", default="configs/navl_aw_jepa_8m.yaml")
    parser.add_argument("--memmap-dir", default=None)
    parser.add_argument("--memmap-dirs", nargs="+", default=None)
    parser.add_argument(
        "--checkpoints-dir",
        nargs="+",
        default=None,
        help="One or more directories scanned recursively for *.best.pt / *.resume.pt checkpoints.",
    )
    parser.add_argument(
        "--only-subdirs",
        nargs="+",
        default=None,
        help="Optional whitelist of subdir names (job IDs) to include from --checkpoints-dir.",
    )
    parser.add_argument(
        "--checkpoint",
        nargs="+",
        default=None,
        help="Explicit checkpoint file paths to evaluate.",
    )
    parser.add_argument(
        "--primary-name",
        default=None,
        help="Substring matching the primary NAVL-AW-JEPA model for paired bootstrap tests.",
    )
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.10)
    parser.add_argument("--purge-bars", type=int, default=96)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-eval-windows", type=int, default=2048)
    parser.add_argument("--max-hedge-paths", type=int, default=128)
    parser.add_argument("--hedge-episode-len", type=int, default=13)
    parser.add_argument("--hedge-step-stride", type=int, default=12)
    parser.add_argument("--har-fit-samples", type=int, default=8192)
    parser.add_argument("--gbdt-fit-samples", type=int, default=16384)
    parser.add_argument("--bootstrap-reps", type=int, default=10_000)
    parser.add_argument("--bootstrap-folds", type=int, default=4)
    parser.add_argument("--block-len", type=int, default=15)
    parser.add_argument("--synthetic-steps", type=int, default=1024)
    parser.add_argument("--strict-paper", action="store_true")
    parser.add_argument(
        "--eval-split",
        default="auto",
        choices=["auto", "val", "test"],
        help="Explicit split to score ('val' keeps test untouched during exploratory runs).",
    )
    parser.add_argument("--eval-seed", type=int, default=202607)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument(
        "--prefer-final",
        action="store_true",
        help="Prefer final converged *.resume.pt over *.best.pt when scanning --checkpoints-dir.",
    )
    parser.add_argument("--skip-classical-baselines", action="store_true")
    parser.add_argument("--output-dir", default="runs/paper_benchmark")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--surface-plan", choices=list(SURFACE_PLANS), default="reference")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    run_benchmark(args)


if __name__ == "__main__":
    main()
