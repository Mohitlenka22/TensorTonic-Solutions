import numpy as np

def sample_var_std(x: list) -> dict:
    """
    Returns a dictionary with variance and standard_deviation.
    """
    # Write code here
    n = len(x)
    x = np.asarray(x)
    X = np.mean(x)
    sum_sq = ((x - X)**2).sum()
    s2 = sum_sq / (n-1)
    s  = np.sqrt(s2)

    return {
        "variance": float(s2),
        "standard_deviation": float(s)
    }