"""Build and load a clean CIFAR-10 ResNet-18 with pixel-space inputs."""

from pathlib import Path

import torch
from torch import nn
from torchvision.models import resnet18


class CleanResNet18(nn.Module):
    """Apply the training normalization before classifying RGB pixels in [0, 1]."""

    def __init__(self, stem, mean, std):
        """Build a ten-class model with the selected stem and RGB statistics."""
        super().__init__()
        if len(mean) != 3 or len(std) != 3 or min(std) <= 0:
            raise ValueError("Provide three RGB means and three positive standard deviations.")
        self.stem = stem
        self.backbone = resnet18(weights=None, num_classes=10)
        if stem == "cifar":
            self.backbone.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
            nn.init.kaiming_normal_(self.backbone.conv1.weight, mode="fan_out", nonlinearity="relu")
            self.backbone.maxpool = nn.Identity()
        elif stem != "standard":
            raise ValueError(f"Unknown ResNet-18 stem: {stem}")
        self.register_buffer("mean", torch.tensor(mean).reshape(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).reshape(1, 3, 1, 1), persistent=False)

    def forward(self, pixels):
        """Return ten logits per image for a BCHW tensor of RGB pixels."""
        return self.backbone((pixels - self.mean) / self.std)


def load_model(path: Path, device, mean=None, std=None):
    """Load model weights, infer the stem, and recover or validate RGB normalization.

    Args:
        path: Checkpoint containing a torchvision ResNet-18 state dictionary.
        device: Device for evaluation.
        mean: Optional override with three training-set RGB means.
        std: Optional override with three training-set RGB standard deviations.

    Returns:
        Tuple of the frozen model in evaluation mode and its checkpoint metadata.
    """
    payload = torch.load(path, map_location="cpu", weights_only=True)
    state = payload
    for key in ("model", "model_state_dict", "state_dict"):
        if key in payload:
            state = payload[key]
            break
    state = {
        name.removeprefix("module.").removeprefix("backbone."): value
        for name, value in state.items()
    }
    stem_by_size = {(3, 3): "cifar", (7, 7): "standard"}
    if "conv1.weight" not in state:
        raise ValueError("Checkpoint has no ResNet-18 conv1.weight entry.")
    stem = stem_by_size.get(tuple(state["conv1.weight"].shape[-2:]))
    if stem is None:
        raise ValueError("Checkpoint has an unsupported ResNet-18 stem.")
    if (mean is None) != (std is None):
        raise ValueError("Supply both --mean and --std to override normalization.")
    if mean is None:
        mean, std = payload.get("mean"), payload.get("std")
    if mean is None or std is None:
        raise ValueError("Checkpoint has no RGB statistics. Supply its training --mean and --std.")
    mean, std = [float(value) for value in mean], [float(value) for value in std]

    model = CleanResNet18(stem, mean, std)
    model.backbone.load_state_dict(state, strict=True)
    model.to(device).requires_grad_(False).eval()
    metadata = {key: payload[key] for key in ("epoch", "val_accuracy", "seed", "val_size") if key in payload}
    metadata.update(stem=stem, mean=mean, std=std)
    return model, metadata
