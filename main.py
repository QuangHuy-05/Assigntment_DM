import sys

try:
    from Clustering.prepare_data import prepare_data
    from Clustering.elbow_method import find_optimal_k
    from Clustering.train import train_model
    from Clustering.mer_n_analyze import analyze_and_merge
    from Clustering.visualize import visualize_clusters  
except ImportError as e:
    print("LOI NGHIEP TRONG: Khong the import duoc cac file step_*.py.")
    print("Hay dam bao 6 file (main.py, step_1_prepare.py, step_2_find_k.py, ...)")
    print("DEU NAM TRONG CUNG MOT THU MUC.")
    print(f"(Loi chi tiet: {e})")
    sys.exit(1) # Dung chuong trinh
# ====================================================================
# 1. Ten file
INPUT_FILE = 'dataset/spotify.csv' # Ten file dau vao (co the co thu muc)
K_PLOT_FILE = 'visual/k_selection_metrics.png'
ANALYSIS_FILE = 'dataset/cluster_analysis_final.csv'
FULL_DATA_FILE = 'spotify_with_clusters_full.csv'
TSNE_PLOT_FILE = 'visual/cluster_visualization_tsne.png'


# 2. Tham so mo hinh
OPTIMAL_K = 10     
SAMPLE_SIZE = 10000   

# ====================================================================

if __name__ == "__main__":
    print("===== BAT DAU QUY TRINH CLUSTERING =====")
    print("\n--- Dang thuc thi Buoc 1: Chuan bi Du lieu ---")
    df_original, features_scaled, features_list = prepare_data(INPUT_FILE)
    print("--- Hoan thanh Buoc 1 ---")


    # --- Buoc 2:---
    print("\n--- Dang thuc thi Buoc 2: Tim K toi uu ---")
    find_optimal_k(features_scaled, K_PLOT_FILE, SAMPLE_SIZE)
    print(f"--- Hoan thanh Buoc 2 (Da luu file: {K_PLOT_FILE}) ---")
    print("\n(Da bo qua Buoc 2. Mo main.py de bat lai neu can.)")


    # --- Buoc 3 ---
    print(f"\n--- Dang thuc thi Buoc 3: Huan luyen Mo hinh (K={OPTIMAL_K}) ---")
    # Goi ham tu `step_3_train.py`
    cluster_labels = train_model(features_scaled, k=OPTIMAL_K)
    print("--- Hoan thanh Buoc 3 ---")


    # --- Buoc 4:---
    print("\n--- Dang thuc thi Buoc 4: Gop va Phan tich ---")
    analyze_and_merge(
        df_original,        # Tu Buoc 1
        cluster_labels,     # Tu Buoc 3
        features_list,      # Tu Buoc 1
        ANALYSIS_FILE,      # Tu Config
        FULL_DATA_FILE      # Tu Config
    )
    print(f"--- Hoan thanh Buoc 4 (Da luu file: {ANALYSIS_FILE} va {FULL_DATA_FILE}) ---")


    # --- Buoc 5: Truc quan hoa ---
    print("\n--- Dang thuc thi Buoc 5: Truc quan hoa ---")
    # Goi ham tu `step_5_visualize.py`
    visualize_clusters(
        features_scaled,   
        cluster_labels,     
        TSNE_PLOT_FILE,     
        SAMPLE_SIZE         
    )
    print(f"--- Hoan thanh Buoc 5 (Da luu file: {TSNE_PLOT_FILE}) ---")
    print("\n(Da bo qua Buoc 5. Mo main.py de bat lai neu can.)")


    print("\n===== QUY TRINH HOAN TAT! =====")