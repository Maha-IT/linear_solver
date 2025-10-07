import numpy as np

def read_system(file_path):
    """
    Reads a linear system from a CSV or TXT file.
    Assumes the last column is the vector b and the rest is matrix A.
    """
    try:
        data = np.loadtxt(file_path, delimiter=',')  # Load data from file
        A = data[:, :-1]  # All columns except last → matrix A
        b = data[:, -1]   # Last column → vector b
        return A, b
    except Exception as e:
        print("Error reading file:", e)
        return None, None
