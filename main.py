import time
from file_reader import read_system # type: ignore
from solvers import gaussian_elimination, jacobi, gauss_seidel # type: ignore
from matrix_tools import determinant, inverse, eigenvalues # type: ignore
from utils import compute_error # type: ignore

def main():
    # Ask user for file path
    file_path = input("Enter the CSV/TXT file path: ")
    A, b = read_system(file_path)
    if A is None:
        return
    
    print("\nMatrix A:\n", A)
    print("Vector b:\n", b)

    # Gaussian Elimination
    start = time.time()
    x_gauss = gaussian_elimination(A, b)
    t_gauss = time.time() - start
    print("\nGauss solution:", x_gauss, "Time:", t_gauss)
    print("Error:", compute_error(A, x_gauss, b))

    # Jacobi method
    start = time.time()
    x_jacobi = jacobi(A, b)
    t_jacobi = time.time() - start
    print("\nJacobi solution:", x_jacobi, "Time:", t_jacobi)
    print("Error:", compute_error(A, x_jacobi, b))

    # Gauss-Seidel method
    start = time.time()
    x_gs = gauss_seidel(A, b)
    t_gs = time.time() - start
    print("\nGauss-Seidel solution:", x_gs, "Time:", t_gs)
    print("Error:", compute_error(A, x_gs, b))

    # Matrix properties
    print("\nDeterminant:", determinant(A))
    inv = inverse(A)
    if inv is not None:
        print("Inverse:\n", inv)
    print("Eigenvalues:", eigenvalues(A))

if __name__ == "__main__":
    main()
