import pandas as pd
import numpy as np
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import seaborn as sns

def visualize_clusters(features_scaled, cluster_labels, tsne_plot_file, sample_size):

    if len(features_scaled) <= sample_size:
        print("  (Buoc 5) Du lieu qua nho, khong can lay mau.")
        features_sample = features_scaled
        labels_sample = cluster_labels
    else:
        print(f"  (Buoc 5) Lay mau ngau nhien {sample_size} diem du lieu...")
        # Lay cung mot chi so ngau nhien cho ca du lieu va nhan
        np.random.seed(42)
        indices = np.random.choice(len(features_scaled), sample_size, replace=False)
        
        features_sample = features_scaled[indices]
        labels_sample = cluster_labels[indices] # Lay truc tiep tu numpy array

    print(f"  (Buoc 5) Dang chay t-SNE . . . ")
    # Da sua loi 'n_iter' thanh 'max_iter'
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000)
    tsne_results = tsne.fit_transform(features_sample)
    print("  (Buoc 5) Da hoan thanh t-SNE.")

    df_plot = pd.DataFrame(tsne_results, columns=['tsne_x', 'tsne_y'])
    df_plot['cluster'] = labels_sample # Khong can .values vi da la numpy
    df_plot['cluster'] = df_plot['cluster'].astype('category') 

    plt.figure(figsize=(14, 10))
    sns.scatterplot(
        data=df_plot,
        x='tsne_x',
        y='tsne_y',
        hue='cluster',  
        palette=sns.color_palette("deep", n_colors=len(df_plot['cluster'].unique())),
        legend='full',
        alpha=0.7 
    )
    plt.title(f'Truc quan hoa {len(df_plot)} bai hat (t-SNE) - K={len(df_plot["cluster"].unique())}', fontsize=16)
    plt.xlabel('t-SNE Component 1')
    plt.ylabel('t-SNE Component 2')
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.savefig(tsne_plot_file) 

if __name__ == "__main__":
    print("Done")