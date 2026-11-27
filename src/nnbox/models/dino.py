"""Frozen pretrained DINOv2 (Oquab et al., 2023), as a feature extractor.

The pretrained network is loaded from torch.hub (`facebookresearch/dinov2`) and
held *outside* the module's parameters and state dict: no optimizer can reach
it, and a checkpoint of a model that holds one does not carry its weights (they
are reloaded from torch.hub). It still follows the module across devices and
dtypes (`.to`, `.cuda`, `.half`), so a model can hold it as a plain attribute.
"""

import torch
from torch import nn

__all__ = ["DINOV2_DIMS", "FrozenDINOv2", "IMAGENET_MEAN", "IMAGENET_STD", "imagenet_normalize"]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Token width of each torch.hub DINOv2 backbone.
DINOV2_DIMS = {"vits14": 384, "vitb14": 768, "vitl14": 1024, "vitg14": 1536}
PATCH_SIZE = 14


def imagenet_normalize(frames):
    """
    Args:
        frames: uint8 images, channels last: (B, H, W, 3).

    Returns:
        float images, ImageNet-normalized, channels first: (B, 3, H, W).
    """
    mean = torch.tensor(IMAGENET_MEAN, device=frames.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=frames.device).view(1, 3, 1, 1)
    return (frames.permute(0, 3, 1, 2).float().div(255) - mean) / std


class FrozenDINOv2(nn.Module):
    """A frozen DINOv2 backbone giving the patch tokens of uint8 frames.

    Always in eval mode and without gradients; not compiled by `torch.compile`
    (it runs eagerly inside a compiled model).

    Args:
        size: the torch.hub backbone, a key of `DINOV2_DIMS` ("vits14", ...).
        image_size: the side of the square frames it will be given; frames of
            another size are refused, so `num_tokens` always holds.
    """

    def __init__(self, size="vits14", image_size=224):
        super().__init__()
        assert size in DINOV2_DIMS, f"no DINOv2 {size!r}; the sizes are {', '.join(DINOV2_DIMS)}"
        assert image_size % PATCH_SIZE == 0, (
            f"image_size ({image_size}) must be divisible by the patch size ({PATCH_SIZE})"
        )
        model = torch.hub.load("facebookresearch/dinov2", f"dinov2_{size}", verbose=False)
        # Not registered as a submodule: see the module docstring.
        object.__setattr__(self, "model", model.requires_grad_(False).eval())
        self.image_size = image_size
        self.emb_dim = DINOV2_DIMS[size]
        self.num_tokens = (image_size // PATCH_SIZE) ** 2

    def _apply(self, fn, recurse=True):
        self.model._apply(fn)          # .to / .cuda / .half reach the hidden network too
        return super()._apply(fn, recurse)

    @torch.compiler.disable
    @torch.no_grad()
    def forward(self, frames):
        """
        Args:
            frames: uint8 images, channels last: (..., image_size, image_size, 3).

        Returns:
            patch tokens: (..., num_tokens, emb_dim), DINOv2's normalized
            patch tokens (`x_norm_patchtokens`).
        """
        assert frames.shape[-3:] == (self.image_size, self.image_size, 3), (
            f"expected frames (..., {self.image_size}, {self.image_size}, 3), "
            f"got {tuple(frames.shape)}"
        )
        lead = frames.shape[:-3]
        x = imagenet_normalize(frames.reshape(-1, *frames.shape[-3:]))
        z = self.model.forward_features(x)["x_norm_patchtokens"]
        return z.reshape(*lead, *z.shape[1:])
