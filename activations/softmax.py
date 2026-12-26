import numpy as np
import torch

def softmax_np(z, dim):
    """
    Compute softmax probabilities along an axis using NumPy.
    
        Subtracting the axis maximum before exponentiating prevents overflow.
    
        Args:
            z: Array-like numeric values.
            dim: Axis along which to normalize.
    
        Returns:
            A NumPy array of softmax probabilities with the same shape as z. 
    """
    z = np.asarray(z, dtype=np.float64)
    z = z - np.max(z, axis=dim, keepdims=True) # Shift values so the largest value is zero, which prevents overflow when exponentiating.
    e = np.exp(z)
    return e/np.sum(e, axis=dim, keepdims=True)

def softmax_torch(z, dim):   
    """    Compute softmax probabilities along a dimension using PyTorch.

    Subtracting the dimension maximum before exponentiating prevents overflow.

    Args:
        z: PyTorch tensor of numeric values.
        dim: Dimension along which to normalize.

    Returns:
        A PyTorch tensor of softmax probabilities with the same shape as z.
    """
    z = z - torch.amax(z, dim=dim, keepdim=True)
    e = torch.exp(z)
    return e/torch.sum(e, dim=dim, keepdim=True)


if __name__ == "__main__":
    print(softmax_np(
        np.array([[1, 2, 3], [1, 2, 3]]), dim=1
    ))

    print(softmax_torch(
        torch.tensor([[1, 2, 3], [1, 2, 3]]), dim=1
    ))