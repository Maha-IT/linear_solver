import numpy as np

def compute_error(A, x, b):
    """
    Compute the residual error ||Ax - b|| using L2 norm
    """
    return np.linalg.norm(np.dot(A, x) - b)

def ascii_plot(values):
    """
    Simple ASCII plot to visualize values in console
    Each value is represented by '#' characters proportional to its magnitude
    """
    for val in values:
        print("#"*int(abs(val)*10))
