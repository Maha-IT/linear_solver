import numpy as np

def gaussian_elimination(A, b):
    """
    Solve Ax = b using Gaussian elimination with partial pivoting.
    """
    n = len(b)
    Ab = np.hstack([A, b.reshape(-1,1)])  # Augmented matrix [A|b]

    # Forward elimination
    for i in range(n):
        max_row = np.argmax(np.abs(Ab[i:, i])) + i  # Pivot selection
        Ab[[i, max_row]] = Ab[[max_row, i]]        # Swap rows
        for j in range(i+1, n):
            factor = Ab[j,i]/Ab[i,i]
            Ab[j,i:] -= factor*Ab[i,i:]            # Eliminate below pivot

    # Back substitution
    x = np.zeros(n)
    for i in range(n-1, -1, -1):
        x[i] = (Ab[i,-1] - np.dot(Ab[i,i+1:n], x[i+1:])) / Ab[i,i]
    return x

def jacobi(A, b, tol=1e-10, max_iter=1000):
    """
    Solve Ax = b using the Jacobi iterative method.
    tol: convergence tolerance
    max_iter: maximum iterations
    """
    n = len(b)
    x = np.zeros(n)  # Initial guess
    for it in range(max_iter):
        x_new = np.zeros_like(x)
        for i in range(n):
            # Sum of A[i,j]*x[j] for j ≠ i
            s = sum(A[i,j]*x[j] for j in range(n) if j != i)
            x_new[i] = (b[i] - s)/A[i,i]  # Update formula
        if np.linalg.norm(x_new - x, ord=np.inf) < tol:
            return x_new  # Converged
        x = x_new
    return x

def gauss_seidel(A, b, tol=1e-10, max_iter=1000):
    """
    Solve Ax = b using Gauss-Seidel iterative method.
    Similar to Jacobi, but uses updated values immediately.
    """
    n = len(b)
    x = np.zeros(n)
    for it in range(max_iter):
        x_new = np.copy(x)
        for i in range(n):
            s = sum(A[i,j]*x_new[j] for j in range(n) if j != i)
            x_new[i] = (b[i] - s)/A[i,i]
        if np.linalg.norm(x_new - x, ord=np.inf) < tol:
            return x_new  # Converged
        x = x_new
    return x
