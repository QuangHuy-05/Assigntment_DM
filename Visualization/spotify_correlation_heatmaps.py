import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# --- Đọc dữ liệu ---
df = pd.read_csv("spotify_clean_with_date.csv")

# --- Loại bỏ các track có popularity = 0 (không mang giá trị phân tích) ---
df = df[df['popularity'] != 0].copy()
print("Số dòng sau khi lọc:", df.shape[0])

# --- Chuyển đổi cột thời gian ---
df['date'] = pd.to_datetime(df['date'], errors='coerce')
df['year'] = df['date'].dt.year

# --- Tạo nhóm năm ---
bins = list(range(2000, 2030, 5))   # [2000, 2005, 2010, 2015, 2020, 2025]
labels = [f"{bins[i]}-{bins[i+1]-1}" for i in range(len(bins)-1)]

df['year_group'] = pd.cut(df['year'], bins=bins, labels=labels, right=False)

# --- Lấy các cột numeric để tính tương quan ---
numeric_cols = df.select_dtypes(include=np.number).columns
print("Các cột số:", numeric_cols.tolist())

# --- Vẽ heatmap tổng quan ---
plt.figure(figsize=(12, 8))
sns.heatmap(df[numeric_cols].corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Tổng quan ma trận tương quan toàn bộ dữ liệu")
plt.tight_layout()
plt.show()

# --- Vẽ heatmap theo từng nhóm 5 năm ---
for group, data in df.groupby('year_group'):
    if len(data) < 2:
        continue  # bỏ qua nhóm quá ít dữ liệu

    corr = data[numeric_cols].corr()

    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
    plt.title(f"Ma trận tương quan (nhóm {group}) – Số mẫu: {len(data)}")
    plt.tight_layout()
    plt.show()
