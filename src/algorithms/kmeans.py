import numpy as np

def k_mean(Z, k):
    eps = 0.005
    max_iter = 300
    N_total = Z.shape[0]
    rand_indices = np.random.choice(N_total, k, replace=False)
    centers = Z[rand_indices]
    diff = 99999999999999
    iteration = 0
    while diff > eps and iteration < max_iter:
        iteration += 1
        clusters = [[] for _ in range(k)]
        for i in range(N_total):
            distances = [np.linalg.norm(centers[j] - Z[i]) for j in range(k)]
            cluster_ind = np.argmin(distances)
            clusters[cluster_ind].append(Z[i])

        old_centers = centers.copy()
        centers = []
        for j in range(k):
            if len(clusters[j]) > 0:
                centers.append(np.mean(clusters[j], axis=0))
            else:
                centers.append(Z[np.random.randint(0, N_total)])
        centers = np.array(centers, dtype=float)
        diff = np.sqrt(np.mean(np.linalg.norm(centers - old_centers, axis=1) ** 2))
    clusters = [np.vstack(c) for c in clusters]
    return clusters, centers

def elbow_method(Z, K_values=range(1, 7)):
    sse_list = []
    for k in K_values:
        clusters, centers = k_mean(Z, k)
        sse = 0
        for i in range(len(centers)):
            if len(clusters[i]) > 0:
                sse += np.sum(np.linalg.norm(clusters[i] - centers[i], axis=1) ** 2)
        sse_list.append(sse)

    return sse_list, K_values