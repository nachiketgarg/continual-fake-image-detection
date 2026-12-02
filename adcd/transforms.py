"""Fixed forensic transforms and robustness augmentations.

The forensic stream of ADCD never sees raw RGB pixels. Instead it receives a
3-channel "forensic map" produced by fixed (non-learned) operators:

    channel 0 - log-magnitude Fourier spectrum of the luminance image
    channel 1 - SRM high-pass residual (the 5x5 "KV" kernel used in steganalysis)
    channel 2 - Laplacian-of-Gaussian style residual (image minus blurred image)

Because these operators contain no trainable parameters they cannot be
forgotten, which gives the continual learner a stable input representation.
"""
from __future__ import annotations

import io
import random

import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter

# --------------------------------------------------------------------------- #
# Fixed operators (all work on batched tensors in [0, 1], shape B x 3 x H x W)
# --------------------------------------------------------------------------- #

_LUMA = torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)

# 5x5 SRM "KV" kernel (Fridrich & Kodovsky, 2012), normalised by 1/12.
_SRM_KV = torch.tensor(
    [
        [-1, 2, -2, 2, -1],
        [2, -6, 8, -6, 2],
        [-2, 8, -12, 8, -2],
        [2, -6, 8, -6, 2],
        [-1, 2, -2, 2, -1],
    ],
    dtype=torch.float32,
) / 12.0


def to_luma(x: torch.Tensor) -> torch.Tensor:
    """RGB batch -> single-channel luminance batch (B x 1 x H x W)."""
    return (x * _LUMA.to(x.device, x.dtype)).sum(dim=1, keepdim=True)


def fft_log_spectrum(gray: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Centred log-magnitude spectrum, standardised per image."""
    spec = torch.fft.fftshift(torch.fft.fft2(gray, norm="ortho"), dim=(-2, -1))
    mag = torch.log(spec.abs() + eps)
    mean = mag.mean(dim=(-2, -1), keepdim=True)
    std = mag.std(dim=(-2, -1), keepdim=True) + eps
    return (mag - mean) / std


def srm_residual(gray: torch.Tensor) -> torch.Tensor:
    """High-pass noise residual using the fixed SRM KV kernel."""
    kernel = _SRM_KV.to(gray.device, gray.dtype).view(1, 1, 5, 5)
    res = F.conv2d(gray, kernel, padding=2)
    return torch.clamp(res, -3.0, 3.0) / 3.0  # truncation as in SRM


def _gaussian_kernel(sigma: float, size: int = 7) -> torch.Tensor:
    ax = torch.arange(size, dtype=torch.float32) - (size - 1) / 2
    g = torch.exp(-(ax**2) / (2 * sigma**2))
    g = g / g.sum()
    return (g[:, None] * g[None, :]).view(1, 1, size, size)


def blur_residual(gray: torch.Tensor, sigma: float = 1.0) -> torch.Tensor:
    """Image minus its Gaussian-blurred copy (fine high-frequency texture)."""
    k = _gaussian_kernel(sigma).to(gray.device, gray.dtype)
    blurred = F.conv2d(gray, k, padding=k.shape[-1] // 2)
    res = gray - blurred
    return res / (res.std(dim=(-2, -1), keepdim=True) + 1e-6)


class ForensicTransform(torch.nn.Module):
    """Stack the three fixed operators into a 3-channel forensic map.

    Registered as an ``nn.Module`` with no parameters so it moves with the
    model between devices but is never updated by the optimiser.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: B x 3 x H x W in [0,1]
        gray = to_luma(x)
        return torch.cat([fft_log_spectrum(gray), srm_residual(gray), blur_residual(gray)], dim=1)


# --------------------------------------------------------------------------- #
# Robustness augmentation (PIL level, applied before the fixed operators)
# --------------------------------------------------------------------------- #


class RandomJPEG:
    """Re-encode the image as JPEG with a random quality factor."""

    def __init__(self, quality=(50, 95), p: float = 0.5):
        self.quality, self.p = quality, p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=random.randint(*self.quality))
        buf.seek(0)
        return Image.open(buf).convert("RGB")


class RandomGaussianBlur:
    def __init__(self, sigma=(0.1, 2.0), p: float = 0.3):
        self.sigma, self.p = sigma, p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        return img.filter(ImageFilter.GaussianBlur(radius=random.uniform(*self.sigma)))


class RandomGaussianNoise:
    """Additive Gaussian noise on a [0,1] tensor."""

    def __init__(self, std=(0.0, 0.03), p: float = 0.3):
        self.std, self.p = std, p

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return x
        return torch.clamp(x + torch.randn_like(x) * random.uniform(*self.std), 0.0, 1.0)


def build_image_transform(image_size: int = 224, train: bool = True, cfg: dict | None = None):
    """torchvision pipeline: PIL image -> float tensor in [0, 1].

    Normalisation is intentionally *not* applied here: the spatial stream
    normalises internally, and the forensic stream needs raw intensities.
    """
    from torchvision import transforms as T

    cfg = cfg or {}
    if not train:
        return T.Compose([T.Resize(image_size), T.CenterCrop(image_size), T.ToTensor()])
    return T.Compose(
        [
            RandomJPEG(tuple(cfg.get("jpeg_quality", (50, 95))), p=cfg.get("jpeg_p", 0.5)),
            RandomGaussianBlur(p=cfg.get("blur_p", 0.3)),
            T.RandomResizedCrop(image_size, scale=tuple(cfg.get("crop_scale", (0.6, 1.0)))),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            RandomGaussianNoise(p=cfg.get("noise_p", 0.3)),
        ]
    )
