import numpy as np

def matrix_transpose(A: list) -> np.ndarray:
    """
    Returns the transposed matrix as a NumPy array.
    """
    # Write code here
    B = np.ndarray([len(A[0]),len(A)])
    for row in range(len(A[0])):
        for col in range(len(A)):
            B[row][col] = A[col][row]
    return B
