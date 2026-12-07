import numpy as np

def _sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Returns elementwise sigmoid values.
    """
    return np.where(z >= 0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))

def train_logistic_regression(X: np.ndarray, y: np.ndarray, lr: float = 0.1, steps: int = 1000) -> tuple[np.ndarray, float]:
    """
    Returns the trained weights and bias as (w, b).
    """
    # Write code here
    n,d = X.shape
    assert y.shape == (n,)
    w = np.zeros(d)
    b = 0.0
    for _ in range(steps):
        r = _sigmoid(X @ w + b) - y      # shape (n,)
        w -= lr * (X.T @ r) / n
        b -= lr * r.mean()
    return [w,b]