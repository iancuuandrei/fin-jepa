"""Memory-bounded spatial encoding must preserve temporal order and batch losses."""

import copy

import pytest
import torch

from fin_jepa.models.encoders import SurfaceWNOEncoder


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
