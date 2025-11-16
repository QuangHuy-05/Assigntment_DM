from sklearn.cluster import KMeans
# import pandas as pd # Khong can pandas o buoc nay nua

def train_model(features_scaled, k):
    print(f"  (Buoc 3) Dang huan luyen mo hinh K-Means voi K={k} tren {len(features_scaled)} bai hat...")
    
    kmeans_final = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans_final.fit(features_scaled)

    cluster_labels = kmeans_final.labels_
    print("  (Buoc 3) Da huan luyen xong.")
    
    return cluster_labels


if __name__ == "__main__":
    print("Done")