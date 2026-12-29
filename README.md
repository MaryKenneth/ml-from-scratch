# ML From Scratch

A growing collection of machine learning, deep learning, and modern LLM components implemented from scratch using
NumPy and PyTorch.

The project focuses on understanding the mathematical foundations of ML algorithms, numerical stability, efficient implementation, testing, and debugging.

## Objectives

- Implement ML algorithms without using library versions of the algorithm itself (for example torch.softmax).
- Develop numerically stable and vectorised solutions.
- Validate implementations against established libraries.
- Test edge cases and numerical correctness.
- Explore computational efficiency and memory usage.

## Implementations

| Category | Implementation | NumPy | PyTorch | Tests |
|---|---|---|---|---|
| Activations | Numerically stable softmax | Done | Done | 11 tests |
| Losses | Binary cross-entropy | Done | - | 6 tests |
| Losses | Categorical cross-entropy | Done | - | 6 tests |
| Losses | Numerically stable cross-entropy | Done | - | 8 tests |

## Softmax

A numerically stable implementation of softmax that subtracts the maximum value before exponentiation to prevent numerical overflow.

Both implementations support multidimensional inputs and normalisation along a specified axis.

Time complexity: O(N)
Space complexity: O(N)

N is the total number of input elements.

The softmax implementations are validated against PyTorch's reference implementation, including:

- Large positive and negative values
- Equal input values
- Single-element inputs
- Multidimensional inputs
- Different normalisation axes

## Cross-Entropy Loss Functions

- Binary cross-entropy for binary classification.
- Categorical cross-entropy for multiclass classification using predicted probabilities and one-hot labels.
- Numerically stable cross-entropy computed directly from logits using log-softmax.

The implementations are validated against PyTorch reference functions, covering extreme values, perfect predictions, incorrect predictions, uniform probabilities and batched inputs.


## Installation

```bash
git clone https://github.com/MaryKenneth/ml-from-scratch.git
cd ml-from-scratch
pip install -r requirements.txt
```

## Testing

Run all unit tests using:

```bash
python -m pytest -v
```

To test only cross-entropy for example:
```bash
python -m pytest tests/test_cross_entropy.py -v
```


## Roadmap

- [ ] Tensor operations
- [ ] Activation functions
- [ ] Loss functions
- [ ] Classical machine learning
- [ ] Evaluation metrics
- [ ] Neural network components
- [ ] Attention mechanisms
- [ ] Transformer architectures
- [ ] LLM inference and KV caching
- [ ] Optimisation algorithms
- [ ] ML debugging
- [ ] Performance benchmarking

## Technologies

Python, NumPy, PyTorch, pytest.

## Project Status

Actively under development. New implementations, tests, and documentation are added incrementally.
