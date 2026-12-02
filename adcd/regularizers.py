"""Adaptive asymmetric parameter regularisation and soft stream decorrelation.

Importance estimation
---------------------
After finishing task t we estimate, for every parameter theta_i, how sensitive
the detector's output is to it. Following Memory Aware Synapses (Aljundi et al.,
2018) we use the magnitude of the gradient of the squared output norm, averaged
over a small held-out set. No labels are needed, it costs one backward pass per
sample batch, and it avoids the full Fisher matrix of EWC.

Asymmetry
---------
Instead of *assuming* that one stream is more stable than the other, ADCD
measures how much each stream contributes to the binary decision on the
held-out set (gradient x activation attribution on the stream embedding).
The resulting stream weights alpha_forensic and alpha_spatial scale the
penalty of each stream. The asymmetry is therefore data-driven and can change
from one task transition to the next.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class AsymmetricImportanceRegularizer:
    def __init__(self, model: nn.Module, exclude=("source_head",)):
        self.exclude = exclude
        self.omega: dict[str, torch.Tensor] = {}
        self.anchor: dict[str, torch.Tensor] = {}
        self.alpha = {"forensic": 1.0, "spatial": 1.0, "heads": 1.0}
        self.n_updates = 0
        self.group_of = {n: g for g, ps in model.stream_parameters().items() for n, _ in ps}

    def _params(self, model):
        return [(n, p) for n, p in model.named_parameters() if p.requires_grad and not n.startswith(self.exclude)]

    @torch.enable_grad()
    def consolidate(self, model: nn.Module, loader, device, max_batches: int = 20) -> dict:
        """Estimate importance on held-out data from the task just learned."""
        was_training = model.training
        model.eval()
        params = self._params(model)
        new_omega = {n: torch.zeros_like(p) for n, p in params}
        attr = {"forensic": 0.0, "spatial": 0.0}
        n_batches = 0
        for b, batch in enumerate(loader):
            if b >= max_batches:
                break
            x = batch["image"].to(device)
            model.zero_grad(set_to_none=True)
            out = model(x)
            # (1) MAS-style parameter importance
            out["binary"].pow(2).mean().backward(retain_graph=True)
            for n, p in params:
                if p.grad is not None:
                    new_omega[n] += p.grad.detach().abs()
            # (2) stream attribution: |d logit / d z_k * z_k|
            z_s, z_f = out["z_spatial"], out["z_forensic"]
            g_s, g_f = torch.autograd.grad(out["binary"].sum(), [z_s, z_f])
            attr["spatial"] += (g_s * z_s).abs().sum(1).mean().item()
            attr["forensic"] += (g_f * z_f).abs().sum(1).mean().item()
            n_batches += 1
        model.zero_grad(set_to_none=True)
        n_batches = max(n_batches, 1)

        # Normalise importance to mean 1 inside each stream so that the
        # stream weight alpha alone controls the asymmetry.
        for group in ("forensic", "spatial", "heads"):
            names = [n for n in new_omega if self.group_of.get(n) == group]
            if not names:
                continue
            mean = torch.cat([new_omega[n].flatten() for n in names]).mean() + 1e-12
            for n in names:
                new_omega[n] = new_omega[n] / mean

        # Running average over tasks (online consolidation).
        k = self.n_updates
        for n, w in new_omega.items():
            self.omega[n] = w if k == 0 or n not in self.omega else (self.omega[n] * k + w) / (k + 1)
        self.anchor = {n: p.detach().clone() for n, p in params}
        self.n_updates += 1

        total = attr["spatial"] + attr["forensic"] + 1e-12
        self.alpha["spatial"] = 2.0 * attr["spatial"] / total
        self.alpha["forensic"] = 2.0 * attr["forensic"] / total
        model.train(was_training)
        return dict(self.alpha)

    def penalty(self, model: nn.Module) -> torch.Tensor:
        if not self.anchor:
            return torch.zeros((), device=next(model.parameters()).device)
        loss = 0.0
        for n, p in self._params(model):
            if n in self.anchor and p.shape == self.anchor[n].shape:
                a = self.alpha.get(self.group_of.get(n, "heads"), 1.0)
                loss = loss + a * (self.omega[n] * (p - self.anchor[n]).pow(2)).sum()
        return loss


def cross_correlation_penalty(z_a: torch.Tensor, z_b: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Mean squared cross-correlation between two batch-standardised embeddings.

    A soft alternative to mutual-information minimisation: it discourages the
    two streams from encoding linearly redundant information but does not force
    full statistical independence.
    """
    if z_a.shape[0] < 2:
        return z_a.new_zeros(())
    za = (z_a - z_a.mean(0)) / (z_a.std(0) + eps)
    zb = (z_b - z_b.mean(0)) / (z_b.std(0) + eps)
    c = za.T @ zb / z_a.shape[0]
    return c.pow(2).mean()
