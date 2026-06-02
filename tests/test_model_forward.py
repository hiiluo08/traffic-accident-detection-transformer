# ruff: noqa: E402

import pytest

torch = pytest.importorskip("torch")

from traffic_accident.models.multitask import MultiTaskAccidentTransformer


def test_multitask_model_forward_shapes():
    model = MultiTaskAccidentTransformer(d_model=64, nhead=8, num_layers=1, dim_ff=128, dropout=0.1)
    model.eval()
    x = torch.randn(2, 7, 1538)
    mask = torch.zeros(2, 7, dtype=torch.bool)
    mask[0, -2:] = True

    with torch.no_grad():
        temporal, spatial, cls_logits, binary_logits, pooled = model(x, src_key_padding_mask=mask)

    assert temporal.shape == (2, 7)
    assert spatial.shape == (2, 2)
    assert cls_logits.shape == (2, 5)
    assert binary_logits.shape == (2, 1)
    assert pooled.shape == (2, 64)
    assert torch.all(temporal[0, -2:] == -1e4)
