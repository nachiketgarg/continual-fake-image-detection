"""Class-balanced reservoir replay memory.

The memory has a fixed *total* budget ``M``. Samples are partitioned into
groups keyed by ``(task_id, binary_label)`` so that every task keeps both
real and fake exemplars. Each group receives an equal quota ``M // n_groups``
and is filled with reservoir sampling (Vitter, 1985), which keeps a uniform
random subset of everything that group has ever offered. When a new task adds
new groups, existing groups are randomly trimmed to the new, smaller quota.

Alongside every image we store the model's outputs at the moment the sample
was inserted (the "dark knowledge" of DER/DER++, Buzzega et al., 2020). During
later tasks the replay loss asks the current model to reproduce those outputs
for the *same stored inputs*, which is what makes output replay well defined.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

import torch


@dataclass
class MemoryItem:
    image: torch.Tensor  # uint8, 3 x H x W (stored compactly)
    binary_label: int  # 0 = real, 1 = fake
    source_label: int  # 0 = real, k = k-th fake source
    binary_logit: float  # model output when stored
    source_logits: torch.Tensor  # model source logits when stored (1-D, length at that time)


class ClassBalancedReservoir:
    def __init__(self, capacity: int, seed: int = 0):
        self.capacity = capacity
        self.groups: dict[tuple[int, int], list[MemoryItem]] = {}
        self.seen: dict[tuple[int, int], int] = {}
        self.rng = random.Random(seed)

    # ------------------------------------------------------------------ #
    def __len__(self) -> int:
        return sum(len(g) for g in self.groups.values())

    @property
    def quota(self) -> int:
        return self.capacity // max(1, len(self.groups))

    def register_groups(self, keys) -> None:
        """Declare the groups of a new task, then shrink older groups to the new quota."""
        for k in keys:
            self.groups.setdefault(k, [])
            self.seen.setdefault(k, 0)
        q = self.quota
        for k, items in self.groups.items():
            if len(items) > q:
                self.rng.shuffle(items)
                del items[q:]

    def add(self, key: tuple[int, int], item: MemoryItem) -> None:
        if key not in self.groups:
            self.register_groups([key])
        self.seen[key] += 1
        items, q = self.groups[key], self.quota
        if len(items) < q:
            items.append(item)
        else:  # reservoir step: keep the new item with probability q / seen
            j = self.rng.randrange(self.seen[key])
            if j < q:
                items[j] = item

    # ------------------------------------------------------------------ #
    def sample(self, batch_size: int, device="cpu") -> dict[str, torch.Tensor] | None:
        """Uniformly sample a mini-batch across all groups (group-balanced)."""
        pool = [it for items in self.groups.values() for it in items]
        if not pool:
            return None
        batch = self.rng.sample(pool, min(batch_size, len(pool)))
        width = max(it.source_logits.numel() for it in batch)
        src = torch.full((len(batch), width), float("nan"))
        for i, it in enumerate(batch):
            src[i, : it.source_logits.numel()] = it.source_logits
        return {
            "image": torch.stack([it.image for it in batch]).float().div(255).to(device),
            "binary_label": torch.tensor([it.binary_label for it in batch], dtype=torch.float32, device=device),
            "source_label": torch.tensor([it.source_label for it in batch], dtype=torch.long, device=device),
            "binary_logit": torch.tensor([it.binary_logit for it in batch], device=device),
            "source_logits": src.to(device),  # NaN marks columns that did not exist yet
        }

    def group_sizes(self) -> dict[str, int]:
        return {f"task{t}/{'fake' if y else 'real'}": len(v) for (t, y), v in sorted(self.groups.items())}

    @staticmethod
    def to_uint8(x: torch.Tensor) -> torch.Tensor:
        return (x.clamp(0, 1) * 255).round().to(torch.uint8).cpu()

    def memory_mb(self) -> float:
        return sum(it.image.numel() for g in self.groups.values() for it in g) / math.pow(2, 20)
