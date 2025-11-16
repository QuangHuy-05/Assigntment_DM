import pandas as pd

def analyze_and_merge(df_original, cluster_labels, features_list, analysis_file, full_output_file):
    
    df_original['cluster'] = cluster_labels
    print(f"  (Buoc 4) Da gop thanh cong {len(df_original)} bai hat voi nhan cum.")

    cluster_analysis = df_original.groupby('cluster')[features_list].mean()
    
    pd.set_option('display.float_format', lambda x: '%.3f' % x)
    print("\n--- (Buoc 4) BANG PHAN TICH DAC DIEM CUM (TRUNG BINH) ---")
    print(cluster_analysis)

    cluster_analysis.to_csv(analysis_file)
    print(f"\n  (Buoc 4) Da luu bang phan tich vao: {analysis_file}")
    
    df_original.to_csv(full_output_file, index=False)
    print(f"  (Buoc 4) Da luu toan bo du lieu (goc + nhan) vao: {full_output_file}")

if __name__ == "__main__":
    print("Done")