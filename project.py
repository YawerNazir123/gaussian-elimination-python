import numpy as np


A = np.array([
    [1, 1, 0],
    [0, 1, 1],
    [1, 0, 1]
], dtype=float)

b = np.array([120, 150, 90], dtype=float)

def gaussian_elimination(A, b):
    n = len(b)

    for i in range(n):
        for j in range(i + 1, n):
            f = A[j][i] / A[i][i]
            for k in range(i, n):
                A[j][k] = A[j][k] - f * A[i][k]
            b[j] = b[j] - f * b[i]

    return A, b

def back_substitution(A, b):
    n = len(b)
    x = np.zeros(n)

    for i in range(n - 1, -1, -1):
        sum_ax = 0
        for j in range(i + 1, n):
            sum_ax += A[i][j] * x[j]
        x[i] = (b[i] - sum_ax) / A[i][i]

    return x

A_new, b_new = gaussian_elimination(A.copy(), b.copy())

solution = back_substitution(A_new, b_new)

print("Solution:")
print("x1 =", solution[0])
print("x2 =", solution[1])
print("x3 =", solution[2])
