from collections import Counter
import numpy as np

def mean_median_mode(x: list) -> dict:
    """
    Returns a dictionary with mean, median, and mode.
    """
    # Write code here
    x.sort()
    count = Counter()
    for val in x: count[val]+=1

    return {
        "mean": np.mean(x, dtype=float),
        "median": float(np.median(x)),
        "mode": float(count.most_common()[0][0])
    }

    
    
    
    
    
        

    