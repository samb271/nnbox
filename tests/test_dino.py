"""FrozenDINOv2 tests, offline: torch.hub.load is replaced by a small stand-in
with DINOv2's `forward_features` interface."""

import pytest
import torch
from torch import nn

from nnbox.models.dino import IMAGENET_MEAN, IMAGENET_STD, FrozenDINOv2, imagenet_normalize

SIZE = 28                       # 2 x 2 patches of 14


class FakeDINOv2(nn.Module):
    """A linear patch projection to 384, returned under DINOv2's key."""

    def __init__(self):
        super().__init__()
        self.proj = nn.Conv2d(3, 384, kernel_size=14, stride=14)

    def forward_features(self, x):
        return {"x_norm_patchtokens": self.proj(x).flatten(2).transpose(1, 2)}


@pytest.fixture
def encoder(monkeypatch):
    torch.manual_seed(0)
    loaded = []

    def load(repo, name, verbose):
        loaded.append((repo, name))
        return FakeDINOv2()

    monkeypatch.setattr(torch.hub, "load", load)
    enc = FrozenDINOv2("vits14", image_size=SIZE)
    assert loaded == [("facebookresearch/dinov2", "dinov2_vits14")]
    return enc


def frames(*lead):
    return torch.randint(0, 256, (*lead, SIZE, SIZE, 3), dtype=torch.uint8)


def test_imagenet_normalize():
    x = torch.full((1, 2, 2, 3), 255, dtype=torch.uint8)
    out = imagenet_normalize(x)
    expected = (1 - torch.tensor(IMAGENET_MEAN)) / torch.tensor(IMAGENET_STD)
    assert out.shape == (1, 3, 2, 2) and torch.allclose(out[0, :, 0, 0], expected)


def test_patch_tokens_keep_leading_dims(encoder):
    assert (encoder.emb_dim, encoder.num_tokens) == (384, 4)
    x = frames(2, 3)
    z = encoder(x)
    assert z.shape == (2, 3, 4, 384)
    assert torch.equal(z[1, 2], encoder(x[1, 2][None])[0])


def test_frozen_and_kept_out_of_the_state_dict(encoder):
    holder = nn.Sequential()
    holder.encoder = encoder
    assert list(holder.parameters()) == [] and holder.state_dict() == {}
    assert not any(p.requires_grad for p in encoder.model.parameters())
    holder.train()
    assert not encoder.model.training
    assert not encoder(frames(1)).requires_grad


def test_follows_dtype_and_device(encoder):
    encoder.double()
    assert encoder.model.proj.weight.dtype == torch.float64
    encoder.to("meta")
    assert encoder.model.proj.weight.device.type == "meta"


def test_refuses_frames_of_another_size(encoder):
    with pytest.raises(AssertionError, match="expected frames"):
        encoder(torch.zeros(1, SIZE + 14, SIZE + 14, 3, dtype=torch.uint8))


def test_refuses_unknown_sizes():
    with pytest.raises(AssertionError, match="no DINOv2"):
        FrozenDINOv2("vits16")
