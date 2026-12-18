"""CUDA graph placement across the machine's cards."""

import pytest
import torch

from kohakugbc_models.kernels.graphs import Graphs


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two CUDA cards")
def test_replay_uses_the_input_device_not_the_current_device():
    device = torch.device("cuda:1")
    first = torch.randn(16, 16, device=device)
    graphs = Graphs(lambda x: x * 2, clone=(0,))
    graphs.warm(1, first)

    second = torch.randn_like(first)
    got = graphs(1, second)
    torch.cuda.synchronize(device)

    assert torch.equal(got, second * 2)
