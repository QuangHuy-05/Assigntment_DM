import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import numpy as np
import sys

def prepare_data(input_filepath):
    print("  (Buoc 1) Dang tai du lieu...")
    try:
        df_original = pd.read_csv(input_filepath)
    except FileNotFoundError:
        print(f"LOI (Buoc 1): Khong tim thay file '{input_filepath}'.")
        sys.exit() 

    features_list = [
        'popularity', 'duration_ms', 'danceability', 'energy', 'key', 'loudness', 
        'mode', 'speechiness', 'acousticness', 'instrumentalness', 'liveness', 
        'valence', 'tempo'
    ]
    df_original['explicit_int'] = df_original['explicit'].astype(int)
    features_list.append('explicit_int')

    df_features = df_original[features_list].copy()
    print(f"  (Buoc 1) Da chon {len(features_list)} dac trung.")

    imputer = SimpleImputer(strategy='median')
    df_features_imputed = imputer.fit_transform(df_features)

    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(df_features_imputed)
    print(f"  (Buoc 1) Da chuan hoa du lieu. Hinh dang: {features_scaled.shape}")

    return df_original, features_scaled, features_list

if __name__ == "__main__":
    print("Done")