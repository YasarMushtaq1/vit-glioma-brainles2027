"""B21 ViT-S/8 model tests: shapes, sliding window, bf16 training step, position embedding, weight transfer."""
import pytest
import torch
import torch.nn.functional as F
from monai.inferers import sliding_window_inference

from src.proposed import b21_vit3d as vit
from src.proposed.b21_vit3d import (
    HEAD_KEYS, MAE3D, ViTEncoder3D, ViTSeg3D, interpolate_pos_embed, load_base_into_specialist, parameter_counts,
)

CUDA = torch.cuda.is_available()
DEVICE = "cuda" if CUDA else "cpu"


@pytest.fixture(scope="module")
def base():
    torch.manual_seed(3)
    return ViTSeg3D(out_channels=3).eval()


def test_01_base_output_shape_three_channels(base):
    with torch.no_grad():
        assert base(torch.randn(1, 4, 64, 64, 64)).shape == (1, 3, 64, 64, 64)


def test_02_specialist_output_shape_one_channel():
    model = ViTSeg3D(out_channels=1).eval()
    with torch.no_grad():
        assert model(torch.randn(2, 4, 32, 48, 64)).shape == (2, 1, 32, 48, 64)


@pytest.mark.skipif(not CUDA, reason="full 128^3 crop needs a GPU")
def test_03_full_crop_shape_on_gpu():
    model = ViTSeg3D(out_channels=3).to(DEVICE).eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        assert model(torch.randn(1, 4, 128, 128, 128, device=DEVICE)).shape == (1, 3, 128, 128, 128)


def test_04_non_multiple_of_patch_input_is_padded_and_cropped(base):
    with torch.no_grad():
        assert base(torch.randn(1, 4, 36, 44, 50)).shape == (1, 3, 36, 44, 50)


def test_05_odd_volume_through_sliding_window(base):
    image = torch.randn(1, 4, 75, 90, 61)
    with torch.no_grad():
        out = sliding_window_inference(image, roi_size=(64, 64, 64), sw_batch_size=2, predictor=base,
                                       overlap=0.5, mode="gaussian")
    assert out.shape == (1, 3, 75, 90, 61) and torch.isfinite(out).all()


def test_06_bf16_forward_backward_all_parameters_get_finite_gradients():
    torch.manual_seed(3)
    model = ViTSeg3D(out_channels=3).to(DEVICE).train()
    size = 128 if CUDA else 32
    x = torch.randn(1, 4, size, size, size, device=DEVICE)
    target = (torch.rand(1, 3, size, size, size, device=DEVICE) > 0.9).float()
    with torch.autocast(DEVICE, dtype=torch.bfloat16):
        logits = model(x)
    assert logits.dtype == torch.bfloat16
    F.binary_cross_entropy_with_logits(logits.float(), target).backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name


def test_07_attention_uses_sdpa(monkeypatch):
    calls = []
    original = F.scaled_dot_product_attention
    monkeypatch.setattr(vit.F, "scaled_dot_product_attention", lambda *a, **k: calls.append(1) or original(*a, **k))
    with torch.no_grad():
        ViTEncoder3D(depth=2)(torch.randn(1, 4, 32, 32, 32))
    assert len(calls) == 2


def test_08_position_embedding_interpolation():
    encoder = ViTEncoder3D()
    pos = encoder.pos_embed
    assert interpolate_pos_embed(pos, encoder.base_grid, encoder.base_grid) is pos
    small = interpolate_pos_embed(pos, encoder.base_grid, (4, 6, 8))
    assert small.shape == (1, 4 * 6 * 8, 384) and torch.isfinite(small).all()
    constant = torch.full_like(pos, 0.25)
    assert torch.allclose(interpolate_pos_embed(constant, encoder.base_grid, (20, 9, 13)), torch.tensor(0.25))


def test_09_base_weights_load_into_specialist_except_head(base):
    specialist = ViTSeg3D(out_channels=1)
    manifest = load_base_into_specialist(specialist, base.state_dict())
    base_state, spec_state = base.state_dict(), specialist.state_dict()
    assert set(base_state) == set(spec_state)
    for name, value in spec_state.items():
        if name in HEAD_KEYS:
            assert value.shape[0] == 1 and base_state[name].shape[0] == 3
        else:
            assert torch.equal(value, base_state[name]), name
    assert all(row["hash_verified"] for row in manifest)
    assert len(manifest) == len(spec_state) - len(HEAD_KEYS)


def test_10_parameter_budget(base):
    counts = parameter_counts(base)
    assert 20e6 <= counts["encoder"] <= 25e6, counts
    assert counts["total"] < 30e6, counts


def test_11_mae_masks_75_percent_and_returns_finite_loss():
    torch.manual_seed(3)
    mae = MAE3D(ViTEncoder3D())
    loss, prediction, mask = mae(torch.randn(2, 4, 64, 64, 64))
    assert torch.isfinite(loss) and loss.ndim == 0
    assert prediction.shape == (2, 512, 8 ** 3 * 4)
    assert torch.allclose(mask.mean(1), torch.tensor(0.75))
    loss.backward()
    assert mae.encoder.pos_embed.grad is not None


def test_12_patchify_matches_patch_embedding_order():
    mae = MAE3D(ViTEncoder3D())
    x = torch.randn(1, 4, 32, 32, 32)
    patches = mae.patchify(x)  # (1, 64, 2048)
    # the first token covers voxels [0:8, 0:8, 0:8]; the second steps along the last (w) axis
    first = x[0, :, :8, :8, :8].permute(1, 2, 3, 0).reshape(-1)
    second = x[0, :, :8, :8, 8:16].permute(1, 2, 3, 0).reshape(-1)
    assert torch.equal(patches[0, 0], first) and torch.equal(patches[0, 1], second)


def test_13_patch16_fallback_builds_and_runs():
    model = ViTSeg3D(out_channels=3, patch=16).eval()
    with torch.no_grad():
        assert model(torch.randn(1, 4, 64, 64, 64)).shape == (1, 3, 64, 64, 64)
