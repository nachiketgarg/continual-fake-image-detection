"""Continual training loop for ADCD.

For every task t in the stream:
  1. grow the source head by one output (the new fake source);
  2. train on the new task's data; if the memory is non-empty, every step also
     replays a memory mini-batch (output replay, DER++-style);
  3. add the asymmetric importance penalty (from tasks < t) and the soft
     cross-stream decorrelation penalty;
  4. after training: update importance weights + stream weights on held-out data
     of task t, insert task-t exemplars into the class-balanced reservoir, and
     evaluate on the test split of every task seen so far.

Total loss (Eq. 3.1 of the thesis):
  L = L_bin + beta * L_src
      + lambda_r * [ L_bin(mem) + MSE(logits(mem), stored logits) ]
      + lambda_reg * sum_k alpha_k * sum_i Omega_i (theta_i - theta*_i)^2
      + lambda_dec * mean(C(z_spatial, z_forensic)^2)
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .buffer import ClassBalancedReservoir, MemoryItem
from .metrics import average_precision, roc_auc, summarise
from .regularizers import AsymmetricImportanceRegularizer, cross_correlation_penalty


@dataclass
class TrainConfig:
    epochs: int = 5
    lr: float = 1e-4
    weight_decay: float = 1e-2
    beta_source: float = 0.3  # weight of the auxiliary source (multi-task) loss
    lambda_replay: float = 1.0
    lambda_reg: float = 1.0
    lambda_decor: float = 0.05
    memory_size: int = 1500
    memory_batch: int = 32
    use_replay: bool = True
    use_reg: bool = True
    use_decor: bool = True
    adaptive_asymmetry: bool = True  # False -> alpha_spatial = alpha_forensic = 1 (symmetric ablation)
    importance_batches: int = 20
    grad_clip: float = 5.0
    log_every: int = 50
    out_dir: str = "runs/default"
    extra: dict = field(default_factory=dict)


@dataclass
class TaskData:
    name: str
    train_loader: object  # augmented training data
    memory_loader: object  # training data without augmentation (to fill the memory)
    heldout_loader: object  # small held-out split for importance estimation
    test_loader: object


class ContinualTrainer:
    def __init__(self, model, cfg: TrainConfig, device="cpu"):
        self.model, self.cfg, self.device = model.to(device), cfg, device
        self.memory = ClassBalancedReservoir(cfg.memory_size)
        self.reg = AsymmetricImportanceRegularizer(self.model)
        self.history: list[dict] = []
        Path(cfg.out_dir).mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    def _replay_loss(self) -> torch.Tensor:
        mem = self.memory.sample(self.cfg.memory_batch, self.device)
        if mem is None:
            return torch.zeros((), device=self.device)
        out = self.model(mem["image"])
        loss = F.binary_cross_entropy_with_logits(out["binary"], mem["binary_label"])
        loss = loss + F.mse_loss(out["binary"], mem["binary_logit"])
        stored = mem["source_logits"]
        cur = out["source"][:, : stored.shape[1]]
        mask = ~torch.isnan(stored)
        if mask.any():
            loss = loss + F.mse_loss(cur[mask], stored[mask])
        return loss

    def _train_task(self, t: int, task: TaskData) -> None:
        cfg = self.cfg
        self.model.add_source(1)
        self.model.train()
        opt = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        total_steps = max(1, cfg.epochs * len(task.train_loader))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total_steps) / total_steps)))
        step = 0
        for epoch in range(cfg.epochs):
            for batch in task.train_loader:
                x = batch["image"].to(self.device)
                yb = batch["binary_label"].float().to(self.device)
                ys = batch["source_label"].long().to(self.device)
                out = self.model(x)
                terms = {
                    "bin": F.binary_cross_entropy_with_logits(out["binary"], yb),
                    "src": cfg.beta_source * F.cross_entropy(out["source"], ys),
                }
                if cfg.use_replay and t > 0:
                    terms["replay"] = cfg.lambda_replay * self._replay_loss()
                if cfg.use_reg and t > 0:
                    terms["reg"] = cfg.lambda_reg * self.reg.penalty(self.model)
                if cfg.use_decor and self.model.streams == "both":
                    terms["decor"] = cfg.lambda_decor * cross_correlation_penalty(out["z_spatial"], out["z_forensic"])
                loss = sum(terms.values())
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
                opt.step()
                sched.step()
                if step % cfg.log_every == 0:
                    parts = " ".join(f"{k}={v.item():.4f}" for k, v in terms.items())
                    print(f"[task {t} {task.name}] epoch {epoch} step {step} loss={loss.item():.4f} ({parts})")
                step += 1

    @torch.no_grad()
    def _fill_memory(self, t: int, task: TaskData) -> None:
        self.model.eval()
        self.memory.register_groups([(t, 0), (t, 1)])
        for batch in task.memory_loader:
            x = batch["image"].to(self.device)
            out = self.model(x)
            for i in range(x.shape[0]):
                y = int(batch["binary_label"][i])
                item = MemoryItem(
                    image=ClassBalancedReservoir.to_uint8(x[i]),
                    binary_label=y,
                    source_label=int(batch["source_label"][i]),
                    binary_logit=float(out["binary"][i]),
                    source_logits=out["source"][i].detach().cpu(),
                )
                self.memory.add((t, y), item)

    @torch.no_grad()
    def evaluate(self, loader) -> dict[str, float]:
        self.model.eval()
        labels, scores = [], []
        for batch in loader:
            out = self.model(batch["image"].to(self.device))
            scores.append(torch.sigmoid(out["binary"]).cpu().numpy())
            labels.append(batch["binary_label"].numpy())
        y, s = np.concatenate(labels), np.concatenate(scores)
        return {"acc": float(((s > 0.5) == (y > 0.5)).mean()), "auc": roc_auc(y, s), "ap": average_precision(y, s)}

    # ------------------------------------------------------------------ #
    def fit_joint(self, joint_task: TaskData, tasks: list[TaskData]) -> dict:
        """Upper-bound baseline: train once on the union of all tasks."""
        T = len(tasks)
        if T > 1:
            self.model.add_source(T - 1)  # _train_task adds the last one
        self._train_task(T - 1, joint_task)
        res = {tk.name: self.evaluate(tk.test_loader) for tk in tasks}
        summary = {m: float(np.mean([r[m] for r in res.values()])) for m in ("acc", "auc", "ap")}
        result = {"tasks": [tk.name for tk in tasks], "per_task": res, "summary": summary}
        with open(Path(self.cfg.out_dir) / "results_joint.json", "w") as f:
            json.dump(result, f, indent=2)
        return result

    def fit_stream(self, tasks: list[TaskData]) -> dict:
        T = len(tasks)
        R = {m: np.full((T, T), np.nan) for m in ("acc", "auc", "ap")}
        for t, task in enumerate(tasks):
            print(f"\n=== Task {t}: {task.name} ===")
            self._train_task(t, task)
            if self.cfg.use_reg:
                alpha = self.reg.consolidate(self.model, task.heldout_loader, self.device, self.cfg.importance_batches)
                if not self.cfg.adaptive_asymmetry:
                    self.reg.alpha.update(forensic=1.0, spatial=1.0)
                    alpha = dict(self.reg.alpha)
                print(f"stream weights after task {t}: {alpha}")
            if self.cfg.use_replay:
                self._fill_memory(t, task)
                print(f"memory: {len(self.memory)} items {self.memory.group_sizes()}")
            for j in range(t + 1):
                res = self.evaluate(tasks[j].test_loader)
                for m in R:
                    R[m][t, j] = res[m]
            row = {m: R[m][t, : t + 1].round(4).tolist() for m in R}
            print(f"after task {t}: {row}")
            self.history.append({"task": task.name, **row, "alpha": dict(self.reg.alpha)})

        summary = {m: summarise(R[m]) for m in R}
        result = {"tasks": [tk.name for tk in tasks], "matrices": {m: R[m].tolist() for m in R}, "summary": summary, "history": self.history}
        with open(Path(self.cfg.out_dir) / "results.json", "w") as f:
            json.dump(result, f, indent=2)
        torch.save(self.model.state_dict(), Path(self.cfg.out_dir) / "model_final.pt")
        return result
