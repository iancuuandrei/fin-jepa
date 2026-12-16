"""Memory-bounded spatial encoding must preserve temporal order and batch losses."""

import copy
from pathlib import Path

import pytest
import torch

from fin_jepa.kernels.triton_ops import fused_real_diagonal_ssm_scan
from fin_jepa.models.encoders import (
    SurfaceWNOEncoder,
    WaveletScatteringLogSig,
    configure_surfaces,
    surface_compile_mode,
)
from fin_jepa.models.navl_aw_jepa import MODEL_PRESETS, NAVLAWJEPA


def test_tuning_excludes_unstable_plans_and_small_timing_deltas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from tune_surfaces import select_plan

    failed = [
        {"plan": "dft_4096", "status": "oom"},
        {"plan": "dft_2048", "status": "ok", "peak_bytes": 86, "seconds": 0.1},
        {"plan": "dft_1024", "status": "feature_mismatch"},
    ]
    with pytest.raises(RuntimeError, match="No stable"):
        select_plan(failed, 85)
    control = {"plan": "reference", "status": "ok", "peak_bytes": 10, "seconds": 1.0}
    candidate = {"plan": "fft_1024", "status": "ok", "peak_bytes": 70, "seconds": 0.98}
    rows = [control, candidate, *failed]
    assert select_plan(rows, 85) == "reference"
    candidate["seconds"] = 0.72
    assert select_plan(rows, 85) == "fft_1024"
    # full_dft_autotune must clear a 5% speedup threshold over full_dft.
    full_rows = [
        control,
        {"plan": "full_dft", "status": "ok", "peak_bytes": 40, "seconds": 0.20},
        {"plan": "full_dft_autotune", "status": "ok", "peak_bytes": 40, "seconds": 0.195},
    ]
    assert select_plan(full_rows, 85) == "full_dft"
    full_rows[-1]["seconds"] = 0.18
    assert select_plan(full_rows, 85) == "full_dft_autotune"


@pytest.mark.parametrize("plan", ["fft_1024", "dft_2048", "full_fft", "full_fft_nhwc", "full_dft"])
@pytest.mark.parametrize(("h", "w"), [(16, 12), (7, 6), (9, 7)])
def test_fast_wno_matches_fft_and_haar(plan: str, h: int, w: int) -> None:
    torch.manual_seed(13)
    original = SurfaceWNOEncoder(4, 16, n_k=h, n_tau=w, n_layers=2, dropout=0.0)
    fast = copy.deepcopy(original)
    configure_surfaces(fast, plan)
    fast.max_frames_per_chunk = 4
    fast.retain_frames = 4
    assert fast.state_dict().keys() == original.state_dict().keys()
    x = torch.randn(3, 5, 4, h, w, requires_grad=True)
    z = x.detach().clone().requires_grad_()
    mask = torch.rand(3, 5, h, w) > 0.4
    ref, actual = original(x, mask), fast(z, mask)
    torch.testing.assert_close(actual, ref, rtol=2e-5, atol=3e-6)
    v = torch.randn_like(ref)
    (ref * v).mean().backward()
    (actual * v).mean().backward()
    torch.testing.assert_close(x.grad, z.grad, rtol=2e-4, atol=1e-6)
    for p, q in zip(original.parameters(), fast.parameters(), strict=True):
        assert q.grad is not None
        torch.testing.assert_close(q.grad, p.grad, rtol=2e-4, atol=1e-6)
    with torch.no_grad():
        torch.testing.assert_close(fast(x), original(x), rtol=2e-5, atol=3e-6)
    configure_surfaces(fast, "reference")
    torch.testing.assert_close(fast(x), original(x), rtol=0, atol=0)


@pytest.mark.parametrize("masked", [False, True])
def test_surface_chunks_match_full_forward_and_backward(masked: bool) -> None:
    torch.manual_seed(73)
    full = SurfaceWNOEncoder(4, 16, n_layers=2, dropout=0.0)
    bounded = copy.deepcopy(full)
    bounded.max_frames_per_chunk = 5  # Split a window and leave a short final chunk.
    surface = torch.randn(3, 4, 4, 16, 12)
    mask = torch.rand(3, 4, 16, 12) > 0.4 if masked else None
    expected = full(surface, mask)
    actual = bounded(surface, mask)
    torch.testing.assert_close(actual, expected)
    weights = torch.randn_like(actual)
    (expected * weights).mean().backward()
    (actual * weights).mean().backward()
    for (name, p), q in zip(full.named_parameters(), bounded.parameters(), strict=True):
        if masked or name != "mask_token":
            assert q.grad is not None, name
        torch.testing.assert_close(q.grad, p.grad, atol=1e-6, rtol=1e-4)
    with torch.inference_mode():
        torch.testing.assert_close(bounded(surface, mask), expected)


def test_checkpoint_replay_preserves_dropout_and_bf16_gradients() -> None:
    torch.manual_seed(41)
    model = SurfaceWNOEncoder(4, 16, n_layers=1, dropout=0.2)
    model.max_frames_per_chunk = 3
    reference = copy.deepcopy(model)
    x = torch.randn(2, 4, 4, 16, 12)
    # Compare identical dropout draws against uncheckpointed chunks.
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        torch.manual_seed(42)
        expected = torch.cat(
            [reference._encode_frames(part, None) for part in x.flatten(0, 1).split(3)]
        )
    expected.float().square().mean().backward()
    rng_after = torch.get_rng_state()
    torch.manual_seed(42)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = model(x).flatten(0, 1)
    actual.float().square().mean().backward()
    torch.testing.assert_close(actual, expected)
    assert torch.equal(torch.get_rng_state(), rng_after)
    for p, q in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad)


def test_full_vram_plan_skips_chunking_and_preserves_ema_and_ssm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(19)
    model = NAVLAWJEPA(MODEL_PRESETS["tiny"])
    configure_surfaces(model, "full_dft")
    assert surface_compile_mode("full_dft") == "default"
    assert surface_compile_mode("full_dft_autotune") == "max-autotune-no-cudagraphs"

    def _forbid_chunks(*_args: object, **_kwargs: object) -> torch.Tensor:
        raise AssertionError("_encode_chunks must not run for full_dft within chunk/retain budget")

    monkeypatch.setattr(model.online_encoder.surface_encoder, "_encode_chunks", _forbid_chunks)
    x = torch.randn(4, 8, 4, 16, 12, requires_grad=True)
    y = model.online_encoder.surface_encoder(x)
    y.mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    # Foreach EMA update matches explicit scalar formula even under channels_last weights.
    ref_model = copy.deepcopy(model)
    with torch.no_grad():
        for p in model.online_encoder.parameters():
            p.add_(0.1)
        for p in ref_model.online_encoder.parameters():
            p.add_(0.1)
        model.update_ema(step=10)
        decay = 0.90 + (ref_model.config.ema_decay - 0.90) * (10.0 / 250.0)
        for po, pt in zip(
            ref_model.online_encoder.parameters(),
            ref_model.target_encoder.parameters(),
            strict=True,
        ):
            pt.data.mul_(decay).add_(po.data, alpha=1.0 - decay)
    for p1, p2 in zip(
        model.target_encoder.parameters(), ref_model.target_encoder.parameters(), strict=True
    ):
        torch.testing.assert_close(p1, p2, rtol=1e-6, atol=1e-6)

    # T == 1 SSM fast path and WaveletScatteringLogSig buffer equivalence.
    decay_1 = torch.rand(5, 1, 12)
    drive_1 = torch.randn(5, 1, 12)
    torch.testing.assert_close(fused_real_diagonal_ssm_scan(decay_1, drive_1), drive_1)

    scat = WaveletScatteringLogSig(8, num_scales=3)
    assert "triu_i" not in scat.state_dict()
    micro = torch.randn(3, 4, 32, 8)
    out = scat(micro)
    assert out.shape == (3, 4, scat.out_dim) and torch.isfinite(out).all()
