import numpy as np

def generate_data(counts=130, std=10):
    centers = np.array([[150, 150],
                        [200, 200],
                        [100, 200]], dtype=float)
    X_list = []
    for c in centers:
        pts = np.random.normal(loc=c, scale=std, size=(counts, 2))
        X_list.append(pts)
    X = np.vstack(X_list)
    return X, centers