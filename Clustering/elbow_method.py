import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
import matplotlib.pyplot as plt

def find_optimal_k(features_scaled, k_plot_file, sample_size):
 
    if len(features_scaled) > sample_size:
        np.random.seed(42)
        indices = np.random.choice(features_scaled.shape[0], sample_size, replace=False)
        features_sample = features_scaled[indices]
    else:
        features_sample = features_scaled

    print(f"  (Buoc 2) Su dung mot mau gom {len(features_sample)} diem du lieu.")

    inertia_values = []
    silhouette_scores = []
    db_scores = []
    k_range = range(2, 16)

    print(f"  (Buoc 2) Dang tinh toan cac chi so cho K tu 2 den 15...")
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(features_sample)
        
        labels = kmeans.labels_
        
        inertia_values.append(kmeans.inertia_)
        silhouette_scores.append(silhouette_score(features_sample, labels))
        db_scores.append(davies_bouldin_score(features_sample, labels))

    print("  (Buoc 2) Da hoan thanh tinh toan.")

    # Ve va luu 3 bieu do
    plt.figure(figsize=(18, 6))

    # Bieu do 1: Elbow Method
    plt.subplot(1, 3, 1)
    plt.plot(k_range, inertia_values, 'bo-')
    plt.xlabel('So luong cum (K)')
    plt.ylabel('Inertia')
    plt.title('Phuong phap Elbow')
    plt.xticks(k_range)
    plt.grid(True)

    # Bieu do 2: Silhouette Score
    plt.subplot(1, 3, 2)
    plt.plot(k_range, silhouette_scores, 'go-')
    plt.xlabel('So luong cum (K)')
    plt.ylabel('Average Silhouette Score')
    plt.title('Chi so Silhouette')
    plt.xticks(k_range)
    plt.grid(True)

    # Bieu do 3: Davies-Bouldin Index
    plt.subplot(1, 3, 3)
    plt.plot(k_range, db_scores, 'ro-')
    plt.xlabel('So luong cum (K)')
    plt.ylabel('Davies-Bouldin Index')
    plt.title('Chi so Davies-Bouldin')
    plt.xticks(k_range)
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(k_plot_file) # Luu file theo ten tu main.py

# Kiem tra xem file nay co dang duoc chay truc tiep khong
if __name__ == "__main__":
    print("Done")