"""Task-stream datasets.

Folder layout (compatible with CDDB, which follows the CNNDetection layout):

    <root>/<task_name>/<split>/**/0_real/*.{png,jpg}
    <root>/<task_name>/<split>/**/1_fake/*.{png,jpg}

Any intermediate sub-folders (e.g. object categories) are allowed; the label
is taken from the nearest ``0_real`` / ``1_fake`` directory in the path.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
from torch.utils.data import Dataset

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


class FolderTaskDataset(Dataset):
    def __init__(self, root: str, task_name: str, task_id: int, split: str, transform, max_per_class: int | None = None):
        from PIL import Image  # noqa: F401  (fail early if Pillow is missing)

        base = Path(root) / task_name / split
        if not base.exists():
            raise FileNotFoundError(f"Missing split folder: {base}")
        real, fake = [], []
        for p in sorted(base.rglob("*")):
            if p.suffix.lower() not in IMG_EXT:
                continue
            parts = set(p.parts)
            if "0_real" in parts:
                real.append(p)
            elif "1_fake" in parts:
                fake.append(p)
        if max_per_class:
            real, fake = real[:max_per_class], fake[:max_per_class]
        self.items = [(p, 0) for p in real] + [(p, 1) for p in fake]
        self.transform, self.task_id = transform, task_id

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        from PIL import Image

        path, y = self.items[i]
        img = self.transform(Image.open(path).convert("RGB"))
        # source label: 0 for every real image, task_id + 1 for the fake source of this task
        return {"image": img, "binary_label": float(y), "source_label": (self.task_id + 1) if y else 0, "task": self.task_id}


class SyntheticTaskDataset(Dataset):
    """Procedurally generated stand-in data for smoke tests ONLY.

    'Real' images are random 1/f (pink) noise textures. The 'fake' images of
    task k add a faint periodic pattern whose spatial frequency depends on k,
    loosely imitating the up-sampling grid of a generator. This exists purely
    to exercise the code path end-to-end on a CPU; numbers obtained on it say
    nothing about real fake-image detection.
    """

    def __init__(self, task_id: int, n: int = 64, size: int = 64, seed: int = 0):
        g = torch.Generator().manual_seed(seed * 1000 + task_id)
        fy = torch.fft.fftfreq(size).view(-1, 1)
        fx = torch.fft.fftfreq(size).view(1, -1)
        radius = torch.sqrt(fx**2 + fy**2).clamp_min(1.0 / size)
        imgs, labels = [], []
        period = 4 + 2 * task_id
        yy, xx = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
        grid = 0.5 * (torch.cos(2 * math.pi * xx / period) + torch.cos(2 * math.pi * yy / period))
        for i in range(n):
            spec = torch.randn(3, size, size, generator=g, dtype=torch.complex64) / radius
            img = torch.fft.ifft2(spec).real
            img = (img - img.amin()) / (img.amax() - img.amin() + 1e-8)
            y = i % 2
            if y:
                img = (img + 0.08 * grid).clamp(0, 1)
            imgs.append(img)
            labels.append(y)
        self.imgs, self.labels, self.task_id = imgs, labels, task_id

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        y = self.labels[i]
        return {"image": self.imgs[i], "binary_label": float(y), "source_label": (self.task_id + 1) if y else 0, "task": self.task_id}
