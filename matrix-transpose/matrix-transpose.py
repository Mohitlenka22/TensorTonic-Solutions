import numpy as np

def matrix_transpose(A: list) -> np.ndarray:
    """
    Returns the transposed matrix as a NumPy array.
    """
    # Write code here
    A = np.asarray(A)
    n, m = A.shape
    A_T = np.zeros((m, n))

    for i in range(n):
        A_T[:, i] = A[i]

    return A_T