"""Asymmetric Dual-stream Continual Detector (ADCD) - network definition.

    image ──► Spatial stream  (RGB  → CNN → projection head) ─┐
                                                              ├─► concat ─► binary head  (real / fake)
    image ──► Forensic stream (fixed FFT/SRM/blur maps → CNN   │           └► source head (real + one
              → projection head)                            ─┘              logit per fake source seen)

The source head grows by one output each time a new generator (task) arrives;
it is an auxiliary multi-task signal following the CDDB finding that
source-aware training improves continual deepfake detection.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .transforms import ForensicTransform

_IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class TinyCNN(nn.Module):
    """Small CPU-friendly encoder used for smoke tests and debugging."""

    def __init__(self, out_dim: int = 64):
        super().__init__()
        chans = [3, 16, 32, out_dim]
        layers = []
        for c_in, c_out in zip(chans[:-1], chans[1:]):
            layers += [nn.Conv2d(c_in, c_out, 3, stride=2, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True)]
        self.net = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.out_dim = out_dim

    def forward(self, x):
        return self.net(x)


def build_encoder(name: str, pretrained: bool = False) -> tuple[nn.Module, int]:
    """Return (encoder without classifier, feature dimension)."""
    if name == "tiny":
        enc = TinyCNN()
        return enc, enc.out_dim
    import torchvision.models as tvm

    if name in {"resnet18", "resnet50"}:
        weights = "DEFAULT" if pretrained else None
        net = getattr(tvm, name)(weights=weights)
        dim = net.fc.in_features
        net.fc = nn.Identity()
        return net, dim
    if name == "efficientnet_b0":
        net = tvm.efficientnet_b0(weights="DEFAULT" if pretrained else None)
        dim = net.classifier[1].in_features
        net.classifier = nn.Identity()
        return net, dim
    raise ValueError(f"Unknown backbone '{name}'")


class ProjectionHead(nn.Module):
    """Two-layer MLP. No L2/cosine normalisation: CDDB reports that such
    normalisation hurts deepfake detection, which relies on subtle magnitudes."""

    def __init__(self, in_dim: int, hidden: int = 256, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, out_dim))

    def forward(self, x):
        return self.net(x)


class ADCD(nn.Module):
    """Dual-stream detector with a binary head and a growing source head."""

    def __init__(
        self,
        spatial_backbone: str = "resnet18",
        forensic_backbone: str = "resnet18",
        pretrained: bool = True,
        proj_hidden: int = 256,
        proj_dim: int = 128,
        streams: str = "both",
    ):
        super().__init__()
        if streams not in {"both", "spatial", "forensic"}:
            raise ValueError("streams must be 'both', 'spatial' or 'forensic'")
        self.streams = streams  # single-stream settings are used for ablations
        self.forensic_tf = ForensicTransform()
        self.spatial_enc, ds = build_encoder(spatial_backbone, pretrained)
        # The forensic stream sees non-natural inputs, so ImageNet weights are
        # only a weak initialisation; we still allow them for faster convergence.
        self.forensic_enc, df = build_encoder(forensic_backbone, pretrained)
        self.spatial_proj = ProjectionHead(ds, proj_hidden, proj_dim)
        self.forensic_proj = ProjectionHead(df, proj_hidden, proj_dim)
        self.feat_dim = 2 * proj_dim
        self.binary_head = nn.Linear(self.feat_dim, 1)
        self.source_head = nn.Linear(self.feat_dim, 1)  # index 0 = "real"; grows per task

    # ------------------------------------------------------------------ #
    # Parameter groups used by the asymmetric regulariser
    # ------------------------------------------------------------------ #
    def stream_parameters(self) -> dict[str, list[tuple[str, nn.Parameter]]]:
        groups = {"forensic": [], "spatial": [], "heads": []}
        for name, p in self.named_parameters():
            if name.startswith(("forensic_enc", "forensic_proj")):
                groups["forensic"].append((name, p))
            elif name.startswith(("spatial_enc", "spatial_proj")):
                groups["spatial"].append((name, p))
            else:
                groups["heads"].append((name, p))
        return groups

    @torch.no_grad()
    def add_source(self, n_new: int = 1) -> None:
        """Expand the source head by ``n_new`` outputs, keeping old weights."""
        old = self.source_head
        new = nn.Linear(old.in_features, old.out_features + n_new).to(old.weight.device)
        new.weight[: old.out_features] = old.weight
        new.bias[: old.out_features] = old.bias
        self.source_head = new

    # ------------------------------------------------------------------ #
    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: B x 3 x H x W in [0, 1]. Returns (z_spatial, z_forensic)."""
        mean, std = _IMAGENET_MEAN.to(x.device), _IMAGENET_STD.to(x.device)
        dim = self.feat_dim // 2
        if self.streams in {"both", "spatial"}:
            z_s = self.spatial_proj(self.spatial_enc((x - mean) / std))
        else:
            z_s = x.new_zeros(x.shape[0], dim, requires_grad=True)
        if self.streams in {"both", "forensic"}:
            z_f = self.forensic_proj(self.forensic_enc(self.forensic_tf(x)))
        else:
            z_f = x.new_zeros(x.shape[0], dim, requires_grad=True)
        return z_s, z_f

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        z_s, z_f = self.encode(x)
        z = torch.cat([z_s, z_f], dim=1)
        return {
            "binary": self.binary_head(z).squeeze(1),  # logit of P(fake)
            "source": self.source_head(z),
            "z_spatial": z_s,
            "z_forensic": z_f,
        }
