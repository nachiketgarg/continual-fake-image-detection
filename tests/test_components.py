import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adcd import ADCD, ClassBalancedReservoir, MemoryItem, cross_correlation_penalty  # noqa: E402
from adcd.metrics import average_forgetting, backward_transfer, roc_auc  # noqa: E402
from adcd.regularizers import AsymmetricImportanceRegularizer  # noqa: E402
from adcd.transforms import ForensicTransform  # noqa: E402


def _item(y, t=0):
    return MemoryItem(torch.zeros(3, 8, 8, dtype=torch.uint8), y, (t + 1) * y, 0.0, torch.zeros(t + 2))


def test_forensic_transform_shape_and_no_params():
    tf = ForensicTransform()
    out = tf(torch.rand(2, 3, 32, 32))
    assert out.shape == (2, 3, 32, 32)
    assert sum(p.numel() for p in tf.parameters()) == 0
    assert torch.isfinite(out).all()


def test_reservoir_respects_budget_and_balance():
    mem = ClassBalancedReservoir(capacity=40, seed=0)
    for t in range(4):
        mem.register_groups([(t, 0), (t, 1)])
        for i in range(200):
            mem.add((t, i % 2), _item(i % 2, t))
        assert len(mem) <= 40
    sizes = list(mem.group_sizes().values())
    assert len(sizes) == 8 and max(sizes) - min(sizes) <= 1


def test_memory_sample_pads_source_logits():
    mem = ClassBalancedReservoir(capacity=10)
    mem.add((0, 1), _item(1, 0))
    mem.add((1, 1), _item(1, 1))
    batch = mem.sample(2)
    assert batch["source_logits"].shape == (2, 3)
    assert torch.isnan(batch["source_logits"]).sum() == 1


def test_source_head_growth_keeps_old_weights():
    m = ADCD("tiny", "tiny", pretrained=False, proj_hidden=16, proj_dim=8)
    w = m.source_head.weight.detach().clone()
    m.add_source(2)
    assert m.source_head.out_features == 3
    assert torch.equal(m.source_head.weight[:1], w)


@pytest.mark.parametrize("streams", ["both", "spatial", "forensic"])
def test_forward_shapes(streams):
    m = ADCD("tiny", "tiny", pretrained=False, proj_hidden=16, proj_dim=8, streams=streams)
    out = m(torch.rand(4, 3, 32, 32))
    assert out["binary"].shape == (4,) and out["z_spatial"].shape == (4, 8)


def test_regularizer_zero_at_anchor_positive_after_change():
    m = ADCD("tiny", "tiny", pretrained=False, proj_hidden=16, proj_dim=8)
    reg = AsymmetricImportanceRegularizer(m)
    loader = [{"image": torch.rand(4, 3, 32, 32)} for _ in range(2)]
    alpha = reg.consolidate(m, loader, "cpu")
    assert abs(alpha["forensic"] + alpha["spatial"] - 2.0) < 1e-6
    assert reg.penalty(m).item() == pytest.approx(0.0)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.01)
    assert reg.penalty(m).item() > 0


def test_decorrelation_penalty():
    z = torch.randn(256, 8)
    assert cross_correlation_penalty(z, z).item() > cross_correlation_penalty(z, torch.randn(256, 8)).item()


def test_metrics():
    R = np.array([[0.9, np.nan], [0.7, 0.8]])
    assert backward_transfer(R) == pytest.approx(-0.2)
    assert average_forgetting(R) == pytest.approx(0.2)
    assert roc_auc(np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.35, 0.8])) == pytest.approx(0.75)
