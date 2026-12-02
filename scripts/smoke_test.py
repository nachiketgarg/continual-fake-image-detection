"""End-to-end smoke test on synthetic data (CPU, < 1 minute).

Runs a 3-task stream through the full ADCD pipeline (dual stream, growing
source head, class-balanced reservoir, asymmetric importance regularisation,
decorrelation) using a tiny CNN. It checks that the code runs and produces the
expected outputs; the synthetic data is NOT a fake-image benchmark and the
printed numbers must not be reported as experimental results.

    python scripts/smoke_test.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adcd import ADCD, ContinualTrainer, TaskData, TrainConfig  # noqa: E402
from adcd.data import SyntheticTaskDataset  # noqa: E402


def main():
    torch.manual_seed(0)
    tasks = []
    for t in range(3):
        train = SyntheticTaskDataset(t, n=64, seed=0)
        test = SyntheticTaskDataset(t, n=32, seed=1)
        tasks.append(
            TaskData(
                name=f"synthetic_{t}",
                train_loader=DataLoader(train, batch_size=16, shuffle=True, drop_last=True),
                memory_loader=DataLoader(train, batch_size=16),
                heldout_loader=DataLoader(test, batch_size=16),
                test_loader=DataLoader(test, batch_size=16),
            )
        )
    model = ADCD(spatial_backbone="tiny", forensic_backbone="tiny", pretrained=False, proj_hidden=64, proj_dim=32)
    cfg = TrainConfig(epochs=2, lr=1e-3, memory_size=48, memory_batch=16, log_every=10, out_dir="runs/smoke_test")
    result = ContinualTrainer(model, cfg, "cpu").fit_stream(tasks)

    assert model.source_head.out_features == 4, "source head should grow to real + 3 sources"
    assert len(result["matrices"]["acc"]) == 3
    print("\nSmoke test passed. Output written to runs/smoke_test/results.json")


if __name__ == "__main__":
    main()
