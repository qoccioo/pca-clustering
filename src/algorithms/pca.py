import numpy as np

def PCA(X):
    X_transformed = X.copy()
    for col in range(X.shape[1]):
        n_th_column = X_transformed[:, col]
        mean_val = n_th_column.mean()
        std_val = np.std(n_th_column)
        X_transformed[:, col] = (n_th_column - mean_val) / std_val
    cov_matrix = (X_transformed.T @ X_transformed) / (X_transformed.shape[0] - 1)
    eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)
    sorted_eig_ind = np.argsort(eigenvalues)[::-1]
    v1, v2 = eigenvectors[:, sorted_eig_ind[0]], eigenvectors[:, sorted_eig_ind[1]]
    Z_new = X_transformed @ np.hstack([v1.reshape(-1, 1), v2.reshape(-1, 1)])
    return Z_new