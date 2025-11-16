import streamlit as st
import pandas as pd

# --- Cấu hình trang web ---
st.set_page_config(layout="wide", page_title="Demo Phân cụm K-Means")
st.title("📊 Demo Trực quan - Phân cụm Âm nhạc K-Means")
st.write("Ứng dụng này minh họa kết quả phân cụm 10 nhóm (K=10) từ bộ dữ liệu Spotify.")

# --- Phần 1: Tải và Phân tích Dữ liệu ---

# Đây là phần "Trích xuất ý nghĩa"
# Chúng ta định nghĩa ý nghĩa của 10 cụm dựa trên phân tích Bảng 1 (Centroids)
CLUSTER_INTERPRETATIONS = {
    0: "🎼 Cụm 0: Cổ điển / Ambient",
    1: "☀️ Cụm 1: Pop / Dance (Hòa thanh Trưởng)",
    2: "🎧 Cụm 2: Nhạc điện tử / Techno (Không lời, dài)",
    3: "🏟️ Cụm 3: Nhạc Live / Thu âm trực tiếp",
    4: "🌙 Cụm 4: Pop / Dance (Hòa thanh Thứ)",
    5: "🤔 Cụm 5: Podcast (Thời lượng cực dài)", # Dựa trên phân tích (duration 3 triệu ms)
    6: "🔥 Cụm 6: Nhạc Năng lượng cao (Tempo nhanh)",
    7: "🎤 Cụm 7: Rap / Hip-Hop (100% Explicit)",
    8: " acousticness cao)",
    9: "🗣️ Cụm 9: Podcast / Nội dung nói (Speechiness cao)"
}

@st.cache_data
def load_data(file_path):
    """Hàm để tải dữ liệu từ file CSV và cache lại."""
    try:
        df = pd.read_csv(file_path)
        return df
    except FileNotFoundError:
        st.error(f"LỖI: Không tìm thấy file '{file_path}'. Vui lòng đảm bảo file này nằm cùng thư mục với `demo.py`.")
        return None

# Tải dữ liệu từ các file
centroids_df = load_data("dataset\cluster_analysis_final.csv")
songs_df = load_data("spotify_with_clusters_full.csv")

# --- Giao diện ---
if centroids_df is not None and songs_df is not None:
    
    # =====================================================================
    # PHẦN 1: TRÌNH BÀY PHÂN TÍCH VÀ KIỂM CHỨNG
    # =====================================================================
    st.header("Phần 1: Phân tích & Kiểm chứng Cụm")
    st.write("Chúng ta sẽ kiểm tra xem các 'bản sắc' (centroid) có khớp với các bài hát thực tế không.")

    # Tạo 2 cột
    col1, col2 = st.columns([1, 2])

    with col1:
        # Chọn 1 cụm để phân tích
        cluster_list = [f"Cụm {i}" for i in range(10)]
        selected_cluster_name = st.selectbox("Chọn một cụm để phân tích:", 
                                             CLUSTER_INTERPRETATIONS.values())
        
        # Lấy ID cụm từ tên đã chọn
        selected_id = [k for k, v in CLUSTER_INTERPRETATIONS.items() if v == selected_cluster_name][0]

        st.subheader(f"Diễn giải: {CLUSTER_INTERPRETATIONS[selected_id]}")
        
        # Hiển thị dữ liệu Centroid của cụm đó
        st.write(f"**Dữ liệu Centroid (Bản sắc trung bình) của Cụm {selected_id}:**")
        cluster_data = centroids_df[centroids_df['cluster'] == selected_id].drop('cluster', axis=1)
        st.dataframe(cluster_data.T) # .T để xoay bảng cho dễ đọc

    with col2:
        # --- Demo "Kiểm chứng cụm" (Ý tưởng 2) ---
        st.subheader(f"Kiểm chứng: Các bài hát mẫu từ Cụm {selected_id}")
        # Lọc các bài hát thuộc cụm đã chọn
        sample_songs = songs_df[songs_df['cluster'] == selected_id]
        
        if sample_songs.empty:
            st.warning(f"Không có bài hát mẫu nào cho Cụm {selected_id} trong file `spotify_songs_with_clusters.csv`.")
        else:
            st.dataframe(sample_songs[['track_name', 'artists']], height=300, use_container_width=True)

    st.markdown("---")

    # =====================================================================
    # PHẦN 2: DEMO ỨNG DỤNG (HỆ GỢI Ý)
    # =====================================================================
    st.header("Phần 2: Demo Ứng dụng - Hệ gợi ý 'Cùng Bản sắc'")
    st.write("Chọn một bài hát và hệ thống sẽ tìm các bài hát khác *trong cùng một cụm* (cùng bản sắc âm nhạc).")

    # Chọn 1 bài hát từ CSDL mẫu
    song_list = songs_df['track_name'] + " - " + songs_df['artists']
    selected_song_name = st.selectbox("Chọn một bài hát để tìm nhạc tương tự:", song_list)
    
    if selected_song_name:
        # Tách lại tên bài hát
        track_name_only = selected_song_name.split(" - ")[0]
        
        # 1. Tìm cụm của bài hát đó
        song_info = songs_df[songs_df['track_name'] == track_name_only].iloc[0]
        song_cluster_id = song_info['cluster']
        
        st.info(f"Bài hát **{song_info['track_name']}** thuộc **{CLUSTER_INTERPRETATIONS[song_cluster_id]}**.")
        
        # 2. Lọc tất cả bài hát khác trong cùng cụm đó
        recommendations = songs_df[
            (songs_df['cluster'] == song_cluster_id) &  # Cùng cụm
            (songs_df['track_name'] != song_info['track_name']) # Nhưng không phải chính nó
        ]
        
        # 3. Hiển thị kết quả
        st.subheader("Gợi ý các bài hát tương tự:")
        st.dataframe(recommendations[['track_name', 'artists']], use_container_width=True)

else:
    st.error("Một hoặc cả hai file CSV (`centroids.csv`, `spotify_songs_with_clusters.csv`) không được tải thành công. Vui lòng kiểm tra lại file.")