import numpy as np
import torch
import pytest
from activations.softmax import softmax_np, softmax_torch

@pytest.mark.parametrize("z, dim", [
    ([1,2,3], 0),
    ([[1,2,3],[4,5,6]], 0),
    ([5,5,5], 0),
    ([1000,1001,1002], 0),
    ([-1001,-1002,-1003], 0),
    ([[1,2,3],[4,5,6]], 1),
    ([[1,2,3,4],[5,6,7,8]], 1),
    ([7], 0),
    ([[1, 2], [3, 4]], 1),
    ([[1, 2], [3, 4]], 0),
])
def test_softmax(z, dim):
    x = torch.tensor(z, dtype=torch.float32)
    expected = torch.softmax(x, dim=dim)

    torch.testing.assert_close(softmax_torch(x, dim=dim), expected)

def test_random_inputs():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4, 6, 8)) * 50
    for dim in (0, 1, 2, -1):
        expected = torch.softmax(torch.tensor(x), dim=dim).numpy()
        np.testing.assert_allclose(softmax_np(x, dim=dim), expected, rtol=1e-6)
    np.testing.assert_allclose(softmax_np(np.array(z), dim=dim), expected.numpy(), rtol=1e-5, atol=1e-8)
