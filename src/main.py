import matplotlib.pyplot as plt
import numpy as np
from algorithms.kmeans import k_mean, elbow_method
from algorithms.pca import PCA
from data.generator import generate_data
from data.transformer import dimension_expansion

def main():
    X, real_centers = generate_data()
    X_expanded = dimension_expansion(X)
    Z_new = PCA(X_expanded)
    sse_list, K_values = elbow_method(Z_new, K_values=range(1, 10))
    clusters, centers = k_mean(Z_new, 3)

    sse_diff = [sse_list[i] - sse_list[i+1] for i in range(len(sse_list)-1)]
    sse_div = [sse_diff[i] / sse_diff[i+1] for i in range(len(sse_diff)-1)]
    print(f"Optimal count of clusters = {np.argmax(sse_div)+2}")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    colors = ['blue', 'red', 'green']

    for i in range(3):
        axes[0].scatter(X[:, 0], X[:, 1], marker='X', s=25,color=colors[0])
    axes[0].scatter(real_centers[:, 0], real_centers[:, 1], marker='o', s=80,color='yellow', edgecolor='black', linewidths=1, label='Исходные центры')
    axes[0].set_title('Initial data')
    axes[0].set_xlabel('X1')
    axes[0].set_ylabel('X2')
    axes[0].axis('equal')
    axes[0].grid(True, alpha=0.35)
    axes[0].legend(loc='best')

    for i in range(3):
        if len(clusters[i]) > 0:
            axes[1].scatter(clusters[i][:, 0], clusters[i][:, 1], marker='X', s=25,
                            color=colors[i], label=f'Кластер {i}')
    axes[1].scatter(centers[:, 0], centers[:, 1], marker='o', s=80, color='yellow',
                    edgecolor='black', linewidths=1, label='Cluster centers')
    axes[1].set_title('Clustering results k-means (k=3)')
    axes[1].set_xlabel('Main component 1')
    axes[1].set_ylabel('Main component 2')
    axes[1].axis('equal')
    axes[1].grid(True, alpha=0.35)
    axes[1].legend(loc='best')

    axes[2].plot(list(K_values), sse_list, marker='o')
    axes[2].set_xlabel('k (amount clusters)')
    axes[2].set_ylabel('SSE')
    axes[2].set_title('Elbow method')
    axes[2].grid(True)
    axes[2].axvline(x=3, color='red', linestyle='--',label=f'Optimal k = {3}')
    axes[2].legend()

    plt.tight_layout()
    plt.show()

main()
