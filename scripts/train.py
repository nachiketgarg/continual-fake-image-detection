"""Train ADCD on a stream of tasks described by a YAML config.

Usage:
    python scripts/train.py --config configs/cddb_easy.yaml
    python scripts/train.py --config configs/cddb_easy.yaml --set train.use_reg=false out_dir=runs/no_reg
    python scripts/train.py --config configs/cddb_easy.yaml --set joint=true out_dir=runs/joint      # upper bound
    python scripts/train.py --config configs/cddb_easy.yaml \
        --set train.use_replay=false train.use_reg=false out_dir=runs/finetune                       # lower bound
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import ConcatDataset, DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adcd import ADCD, ContinualTrainer, TaskData, TrainConfig  # noqa: E402
from adcd.data import FolderTaskDataset  # noqa: E402
from adcd.transforms import build_image_transform  # noqa: E402


def apply_overrides(cfg: dict, overrides: list[str]) -> dict:
    for item in overrides:
        key, value = item.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(value)
    return cfg


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_tasks(cfg: dict) -> list[TaskData]:
    d = cfg["data"]
    size, bs, nw = d.get("image_size", 224), d.get("batch_size", 32), d.get("num_workers", 4)
    train_tf = build_image_transform(size, train=True, cfg=d.get("augment", {}))
    eval_tf = build_image_transform(size, train=False)
    tasks = []
    for t, name in enumerate(d["tasks"]):
        mpc = d.get("max_per_class")
        train = FolderTaskDataset(d["root"], name, t, "train", train_tf, mpc)
        train_plain = FolderTaskDataset(d["root"], name, t, "train", eval_tf, mpc)
        val = FolderTaskDataset(d["root"], name, t, d.get("val_split", "val"), eval_tf)
        test_split = d.get("test_split", "val")
        if not (Path(d["root"]) / name / test_split).exists():  # e.g. GenImage has no test split
            print(f"[warn] {name}: no '{test_split}' split, evaluating on '{d.get('val_split', 'val')}'")
            test_split = d.get("val_split", "val")
        test = FolderTaskDataset(d["root"], name, t, test_split, eval_tf)
        heldout_idx = np.random.permutation(len(val))[: d.get("heldout_size", 500)]
        tasks.append(
            TaskData(
                name=name,
                train_loader=DataLoader(train, bs, shuffle=True, num_workers=nw, drop_last=True),
                memory_loader=DataLoader(train_plain, bs, shuffle=True, num_workers=nw),
                heldout_loader=DataLoader(Subset(val, heldout_idx), bs, shuffle=False, num_workers=nw),
                test_loader=DataLoader(test, bs, shuffle=False, num_workers=nw),
            )
        )
    return tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="dotted overrides, e.g. train.lambda_reg=0.5")
    args = ap.parse_args()
    cfg = apply_overrides(yaml.safe_load(open(args.config)), args.set)
    seed_everything(cfg.get("seed", 0))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = ADCD(**cfg.get("model", {}))
    train_cfg = TrainConfig(**cfg.get("train", {}), out_dir=cfg.get("out_dir", "runs/default"))
    trainer = ContinualTrainer(model, train_cfg, device)
    tasks = build_tasks(cfg)
    if cfg.get("joint", False):  # upper-bound baseline: one pass over the union of all tasks
        d = cfg["data"]
        union = ConcatDataset([tk.train_loader.dataset for tk in tasks])
        joint = TaskData("joint", DataLoader(union, d.get("batch_size", 32), shuffle=True,
                                             num_workers=d.get("num_workers", 4), drop_last=True), None, None, None)
        result = trainer.fit_joint(joint, tasks)
    else:
        result = trainer.fit_stream(tasks)
    print("\nSummary:", result["summary"])


if __name__ == "__main__":
    main()
