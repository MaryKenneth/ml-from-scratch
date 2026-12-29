import torch
import numpy as np
from numpy.typing import NDArray


def binary_cross_entropy(y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
    # y_true: true labels (0 or 1)
    # y_pred: predicted probabilities
    # Hint: clip y_pred to [1e-7, 1 - 1e-7] to avoid log(0)
    # return round(your_answer, 4)
    p = np.clip(y_pred, 1e-7, 1 - 1e-7)
    loss = -np.mean(y_true * np.log(p) + (1-y_true) * np.log(1-p))
    return loss

def categorical_cross_entropy(y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
    # y_true: one-hot encoded true labels (shape: n_samples x n_classes)
    # y_pred: predicted probabilities (shape: n_samples x n_classes)
    # Hint: clip y_pred to [1e-7, 1 - 1e-7] to avoid log(0)
    # return round(your_answer, 4)
    p = np.clip(y_pred, 1e-7, 1 - 1e-7)
    loss = -np.mean(np.sum(y_true * np.log(p), axis=1))
    return loss

def stable_cross_entropy(logits, targets):
    # TODO: numerically stable mean cross-entropy

    z = logits - torch.amax(logits, dim=-1, keepdim=True)
    log_probs = z - torch.log(torch.sum(torch.exp(z), dim=-1, keepdim=True))
 
    loss = -log_probs.gather(1, targets.unsqueeze(1)).squeeze(1).mean()

    return loss