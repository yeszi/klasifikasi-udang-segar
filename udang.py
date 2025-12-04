import os
import cv2
import numpy as np
from collections import Counter
from PIL import Image
import streamlit as st
from sklearn.naive_bayes import GaussianNB
import pandas as pd # Tambahkan pandas untuk tabel perbandingan yang rapi

# === 1. KONFIGURASI ===
IMG_SIZE = (100, 100)
DATASET_DIR = "data" 
CLASSES = ["udang segar", "udang tidak segar"]  
K = 3

# Ekstrak fitur HSV
def extract_hsv_features(image_path):
    image = cv2.imread(image_path)
    if image is None: return None 
    image = cv2.resize(image, IMG_SIZE)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    return [np.mean(h), np.mean(s), np.mean(v)]

# Load data training
@st.cache_resource
def load_dataset():
    features, labels = [], []
    total_files = 0
    
    if not os.path.exists(DATASET_DIR):
        return None, None, f"Folder '{DATASET_DIR}' tidak ditemukan!"

    for label in CLASSES:
        folder = os.path.join(DATASET_DIR, label)
        if not os.path.exists(folder):
            st.warning(f"⚠️ Folder '{folder}' tidak ditemukan.")
            continue
        
        files = os.listdir(folder)
        for fname in files:
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                path = os.path.join(folder, fname)
                feats = extract_hsv_features(path)
                if feats is not None:
                    features.append(feats)
                    labels.append(label)
                    total_files += 1

    if total_files == 0:
        return None, None, "Tidak ada gambar ditemukan."
        
    return np.array(features), np.array(labels), None

# KNN dengan Probability
def knn_predict_proba(test_point, X_train, y_train, k=3):
    distances = np.linalg.norm(X_train - test_point, axis=1)
    nearest_indices = np.argsort(distances)[:k]
    nearest_labels = y_train[nearest_indices]
    
    # Hitung vote terbanyak
    most_common = Counter(nearest_labels).most_common(1)[0]
    pred_label = most_common[0]
    vote_count = most_common[1]
    
    # Hitung persentase (probabilitas)
    probability = (vote_count / k) * 100
    return pred_label, probability

# Histogram HSV
def create_histogram_image(hsv_img):
    hist_size, hist_h, hist_w = 256, 150, 256
    single_hist_canvas = np.zeros((hist_h, hist_w, 3), dtype=np.uint8)
    histograms = []

    for i, color in enumerate([(0, 0, 255), (0, 255, 0), (255, 0, 0)]): 
        hist = cv2.calcHist([hsv_img], [i], None, [hist_size], [0, 256])
        cv2.normalize(hist, hist, 0, hist_h, cv2.NORM_MINMAX)
        canvas = single_hist_canvas.copy()
        for x in range(1, hist_size):
            y1, y2 = int(hist[x - 1]), int(hist[x])
            cv2.line(canvas, (x - 1, hist_h - y1), (x, hist_h - y2), color, 1)
        histograms.append(canvas)

    combined = cv2.hconcat(histograms)
    label_height = 30
    labeled_canvas = np.full((hist_h + label_height, combined.shape[1], 3), 255, dtype=np.uint8)
    labeled_canvas[:hist_h] = combined
    
    font = cv2.FONT_HERSHEY_SIMPLEX
    labels = ['Hue', 'Saturation', 'Value']
    for i in range(3):
        x_pos = i * hist_w + 10
        cv2.putText(labeled_canvas, labels[i], (x_pos, hist_h + 20), font, 0.6, (0, 0, 0), 1)

    return labeled_canvas

# ==== UI STREAMLIT ====
st.set_page_config(page_title="Klasifikasi Udang + Akurasi", layout="wide")
st.title("🦐 Deteksi Kualitas Udang (Dengan Tingkat Keyakinan)")

with st.spinner("Melatih Model..."):
    X_train, y_train, error_msg = load_dataset()

if error_msg:
    st.error(error_msg)
    st.stop()

# Latih NB
model_nb = GaussianNB()
model_nb.fit(X_train, y_train)

# Sidebar
with st.sidebar:
    st.header("⚙️ Pengaturan")
    algo = st.radio("Metode:", ["KNN (K-Nearest Neighbors)", "Naive Bayes"])
    st.info("Upload gambar untuk melihat prediksi dan persentase keyakinan model.")
    
    st.divider()
    st.write("💡 **Tips Akurasi:**")
    st.write("1. Gunakan background yang sama dengan data latih.")
    st.write("2. Pastikan pencahayaan cukup.")
    st.write("3. Crop gambar agar udang memenuhi frame.")

uploaded_file = st.file_uploader("Upload Gambar Udang", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("📸 Gambar Input")
        img = Image.open(uploaded_file)
        st.image(img, use_container_width=True)
        
    img_cv = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    img_resized = cv2.resize(img_cv, IMG_SIZE)
    hsv_img = cv2.cvtColor(img_resized, cv2.COLOR_BGR2HSV)
    
    feats = [
        np.mean(hsv_img[:, :, 0]),
        np.mean(hsv_img[:, :, 1]),
        np.mean(hsv_img[:, :, 2])
    ]

    with col2:
        st.subheader("🔍 Hasil Analisis")
        
        pred_label = ""
        confidence = 0.0

        # --- LOGIKA PREDIKSI BARU ---
        if algo.startswith("KNN"):
            # Pakai fungsi KNN custom kita yg ada probabilitynya
            pred_label, confidence = knn_predict_proba(feats, X_train, y_train, K)
            st.caption(f"Menggunakan {K} tetangga terdekat.")
            
        else:
            # Naive Bayes Probability
            # predict_proba mengembalikan array probabilitas untuk setiap kelas [prob_A, prob_B]
            probs = model_nb.predict_proba([feats])[0]
            class_indices = model_nb.classes_ # Urutan nama kelas di model
            
            # Cari probabilitas tertinggi
            max_index = np.argmax(probs)
            pred_label = class_indices[max_index]
            confidence = probs[max_index] * 100
            
            st.caption("Menggunakan Probabilitas Gaussian.")

        # --- TAMPILAN HASIL ---
        if "tidak" in pred_label.lower():
            st.error(f"### {pred_label.upper()}")
            st.write("Kualitas Kurang Baik")
        else:
            st.success(f"### {pred_label.upper()}")
            st.write("Kualitas Sangat Baik")

        # Tampilkan Progress Bar Keyakinan
        st.write(f"**Tingkat Keyakinan Model:** {confidence:.2f}%")
        st.progress(int(confidence))

        # --- ANALISIS MENGAPA (DEBUGGING) ---
        st.divider()
        st.subheader("🧐 Analisis: Mengapa hasilnya begini?")
        st.write("Perbandingan nilai rata-rata HSV gambar kamu vs Dataset:")
        
        # Hitung rata-rata tiap kelas di dataset untuk perbandingan
        class_stats = []
        for label in CLASSES:
            # Ambil semua data yang labelnya X
            indices = np.where(y_train == label)[0]
            if len(indices) > 0:
                avg_feats = np.mean(X_train[indices], axis=0)
                class_stats.append({
                    "Kategori": label.upper(),
                    "Hue (Warna)": f"{avg_feats[0]:.1f}",
                    "Sat (Pekat)": f"{avg_feats[1]:.1f}",
                    "Val (Terang)": f"{avg_feats[2]:.1f}"
                })
        
        # Tambahkan data input user
        user_stats = {
            "Kategori": "GAMBAR KAMU",
            "Hue (Warna)": f"{feats[0]:.1f}",
            "Sat (Pekat)": f"{feats[1]:.1f}",
            "Val (Terang)": f"{feats[2]:.1f}"
        }
        
        # Buat DataFrame untuk tampilan tabel
        df_stats = pd.DataFrame([user_stats] + class_stats)
        st.table(df_stats)
        
        st.info("Lihat baris 'GAMBAR KAMU'. Nilainya lebih dekat ke angka 'UDANG SEGAR' atau 'UDANG TIDAK SEGAR'? Itulah alasan kenapa model memilih prediksi tersebut.")

    st.write("---")
    st.subheader("📈 Visualisasi Data Warna")
    hist_img = create_histogram_image(hsv_img)
    st.image(cv2.cvtColor(hist_img, cv2.COLOR_BGR2RGB), use_container_width=True)