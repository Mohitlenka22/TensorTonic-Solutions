import numpy as np

def cosine_similarity(a: list, b: list) -> float:
    """
    Returns the cosine similarity as a Python float.
    """
    # Write code here
    num = np.dot(a, b)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(num / denom) if denom else 0.0