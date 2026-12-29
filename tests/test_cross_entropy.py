import numpy as np
import torch
import pytest
import torch.nn.functional as F
from losses.cross_entropy import (
    binary_cross_entropy, 
    categorical_cross_entropy, 
    stable_cross_entropy
)

@pytest.mark.parametrize("y_true, y_pred", [
    # Mixed predictions
    ([0,1,1,1,0,0,1], [0.9,0,0.5,1,0.1,0.7,0.2]),
    # Perfect predictions
    ([0, 1, 0, 1], [0, 1, 0, 1]),
    # Completely incorrect predictions
    ([0, 1, 0, 1], [1, 0, 1, 0]),
    # Uncertain predictions
    ([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]),
    # Single sample
    ([1], [0.8]),
    # Extreme probabilities
    ([0, 1], [1e-12, 1 - 1e-12]),
])
def test_binary_cross_entropy(y_true, y_pred):
    y_true = np.array(y_true, dtype=np.float64)
    y_pred = np.array(y_pred, dtype=np.float64)

    actual = binary_cross_entropy(y_true, y_pred)

    # Match the clipping used in the implementation
    p = np.clip(y_pred, 1e-7, 1 - 1e-7)

    expected = F.binary_cross_entropy(
        torch.tensor(p),
        torch.tensor(y_true)
    )

    np.testing.assert_allclose(
        actual, expected.item(),
        rtol=1e-6, atol=1e-8
    )

@pytest.mark.parametrize("y_true, y_pred", [
    # Normal predictions
    ([[1, 0, 0], [0, 1, 0]],
     [[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]]),

    # Perfect predictions
    ([[1, 0, 0], [0, 1, 0]],
     [[1, 0, 0], [0, 1, 0]]),

    # Completely incorrect predictions
    ([[1, 0, 0], [0, 1, 0]],
     [[0, 1, 0], [1, 0, 0]]),

    # Uniform probabilities
    ([[1, 0, 0]],
     [[1/3, 1/3, 1/3]]),

    # Single sample
    ([[0, 0, 1]],
     [[0.1, 0.2, 0.7]]),

    # Binary classification with two classes
    ([[1, 0], [0, 1]],
     [[0.9, 0.1], [0.3, 0.7]]),
])
def test_categorical_cross_entropy(y_true, y_pred):
    y_true = np.array(y_true, dtype=np.float64)
    y_pred = np.array(y_pred, dtype=np.float64)

    actual = categorical_cross_entropy(y_true, y_pred)

    p = np.clip(y_pred, 1e-7, 1 - 1e-7)

    # Convert one-hot labels to class indices
    targets = torch.tensor(
        np.argmax(y_true, axis=1),
        dtype=torch.long
    )

    expected = F.nll_loss(
        torch.log(torch.tensor(p)),
        targets
    )

    np.testing.assert_allclose(
        actual, expected.item(),
        rtol=1e-6, atol=1e-8
    )

@pytest.mark.parametrize("logits, targets", [
    # Normal logits
    ([[1, 2, 3], [3, 2, 1]], [2, 0]),

    # Large positive logits
    ([[1000, 1001, 1002]], [2]),

    # Large negative logits
    ([[-1000, -1001, -1002]], [0]),

    # Equal logits
    ([[5, 5, 5]], [1]),

    # Confident correct prediction
    ([[100, 0, -100]], [0]),

    # Confident incorrect prediction
    ([[100, 0, -100]], [2]),

    # Multiple samples and classes
    ([[1, 2, 3, 4], [4, 3, 2, 1]], [3, 0]),

    # Single class
    ([[5]], [0]),
])
def test_stable_cross_entropy(logits, targets):
    logits = torch.tensor(logits, dtype=torch.float64)
    targets = torch.tensor(targets, dtype=torch.long)

    actual = stable_cross_entropy(logits, targets)

    expected = F.cross_entropy(logits, targets)

    torch.testing.assert_close(actual, expected)