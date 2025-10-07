import numpy as np

def determinant(A):
    """Compute the determinant of matrix A"""
    return np.linalg.det(A)

def inverse(A):
    """Compute the inverse of A. Returns None if singular."""
    try:
        return np.linalg.inv(A)
    except np.linalg.LinAlgError:
        print("Matrix is singular!")
        return None

def eigenvalues(A):
    """Compute eigenvalues of A"""
    return np.linalg.eigvals(A)
