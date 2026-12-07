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
    w = np.zeros(len(X[0]))
    b = 0
    loss = 0;
    for i in range(steps):
        p = []
        for j in range(len(X)):
            p.append(_sigmoid(np.dot(w,X[j])+b))
            loss += (y[j]*np.log(p[j]) + (1-y[j])*np.log(1-p[j]))
        loss = -loss/len(X)
        grad_l_w = np.dot(np.transpose(X),p-y) / len(X)
        grad_l_b = np.sum(p-y) / len(X)
        w = w - lr * grad_l_w
        b = b - lr * grad_l_b
    return [w,b]