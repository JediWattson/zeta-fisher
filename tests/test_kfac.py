import torch

from zgng.data import xor_dataset
from zgng.fisher_geometry import KFACEstimator, kfac_natural_directions
from zgng.models import PlainMLP


def test_kfac_blocks_and_direction_shapes():
    torch.manual_seed(0)
    model = PlainMLP(2, [3], 2)
    data = xor_dataset()
    estimator = KFACEstimator(model)
    try:
        blocks = estimator.compute(data.x_train, data.y_train)
        assert len(blocks.activations) == 2
        assert len(blocks.preactivation_grads) == 2
        directions = kfac_natural_directions(blocks, damping=1e-2)
        for layer in model.layers:
            assert directions[layer.weight].shape == layer.weight.shape
            assert directions[layer.bias].shape == layer.bias.shape
            assert torch.isfinite(directions[layer.weight]).all()
    finally:
        estimator.close()
