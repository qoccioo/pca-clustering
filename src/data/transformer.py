import numpy as np
from math import sin

def dimension_expansion(X):
    N = len(X)
    new_cords = []
    for i in range(N):
        x1, x2 = X[i][0], X[i][1]
        new_cords.append([x1 + x2, np.log(x1) + x2, sin(x1 * x2)])
    X_expanded = np.hstack([X, np.vstack(new_cords)])
    return X_expanded