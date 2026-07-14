# 💊 Implementasi Algoritma K-Means Untuk Segmentasi Produk Farmasi
## Dengan Uji Validitas Cluster (Silhouette Score & Davies-Bouldin Index)

---

## 📁 Struktur Folder Proyek

```
kmeans_farmasi/
│
├── data/
│   ├── 2021.xlsx                  ← file asli dari SOHO Global Health
│   ├── data_preprocessed.csv      ← output fase 1
│   ├── data_clustered.csv         ← output fase 3 & 4
│   ├── hasil_k_optimal.csv        ← output fase 2
│   └── ringkasan_cluster.csv      ← output fase 3
│
├── notebooks/
│   ├── fase1_preprocessing.ipynb
│   ├── fase2_silhouette_method.ipynb
│   ├── fase3_kmeans_model.ipynb
│   ├── fase4_evaluasi.ipynb
│   └── fase5_visualisasi.ipynb
│
├── streamlit_app/
│   └── app.py                     ← fase 6, aplikasi web
│
├── outputs/
│   ├── plots/                     ← semua gambar grafik (.png)
│   └── models/                    ← model & scaler (.pkl)
│
└── requirements.txt
```

---

## 🛠️ PERSIAPAN AWAL — Setup Lingkungan Kerja

### Langkah 1 — Buka VS Code dan buat folder proyek

Buka terminal di VS Code (`Ctrl + `` ` ``) lalu jalankan:

```bash
# Buat folder proyek
mkdir kmeans_farmasi
cd kmeans_farmasi

# Buat struktur subfolder
mkdir -p data notebooks streamlit_app outputs/plots outputs/models src
```

### Langkah 2 — Buat virtual environment

```bash
# Buat virtual environment bernama 'venv'
python -m venv venv

# Aktifkan virtual environment
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate
```

Setelah aktif, terminal akan tampil `(venv)` di awal baris.

### Langkah 3 — Install semua library

```bash
pip install -r requirements.txt
```

> ⏳ Proses ini memerlukan beberapa menit. Tunggu sampai selesai.

### Langkah 4 — Daftarkan venv ke Jupyter di VS Code

```bash
python -m ipykernel install --user --name=venv --display-name "Python (kmeans_farmasi)"
```

### Langkah 5 — Copy file data

Salin file `2021.xlsx` ke dalam folder `data/`:
```
kmeans_farmasi/data/2021.xlsx
```

### Langkah 6 — Buka folder di VS Code

```bash
code .
```

Atau: **File → Open Folder** → pilih folder `kmeans_farmasi`

---

## 📓 CARA MENJALANKAN NOTEBOOK DI VS CODE

1. Klik file `.ipynb` di panel kiri Explorer
2. Klik **"Select Kernel"** di pojok kanan atas notebook
3. Pilih **"Python (kmeans_farmasi)"**
4. Jalankan setiap cell secara berurutan dengan tombol ▶️ atau `Shift+Enter`

> ⚠️ **Penting:** Jalankan notebook secara berurutan FASE 1 → 2 → 3 → 4 → 5 karena setiap fase menyimpan output yang dipakai fase berikutnya.

---

## 🔄 FASE 1 — Preprocessing Data

**File:** `notebooks/fase1_preprocessing.ipynb`

### Apa yang dilakukan:

| Langkah | Proses | Detail |
|---------|--------|--------|
| 1 | Load Data | Baca `2021.xlsx` menggunakan pandas |
| 2 | Hapus Duplikat | `drop_duplicates()` |
| 3 | Missing Value | KOTA → `'TIDAK DIKETAHUI'`, CHANEL → modus |
| 4 | Filter QTY ≤ 0 | Hapus transaksi retur/negatif |
| 5 | Feature Engineering | Agregasi per produk: Total QTY, Total Nilai, Frekuensi |
| 6 | Boxplot | Visualisasi distribusi sebelum & sesudah capping |
| 7 | IQR Capping | Tangani outlier ekstrem (clip batas bawah-atas) |
| 8 | Log Transformation | `np.log1p()` agar distribusi mendekati normal |
| 9 | Min-Max Normalization | Skala semua fitur ke rentang [0, 1] |
| 10 | Simpan Output | `data_preprocessed.csv` + `scaler.pkl` |

### 3 Fitur Utama yang dihasilkan:

```
total_qty    = SUM(QTY) per produk
total_nilai  = SUM(QTY × HARGA DASAR) per produk
frekuensi    = COUNT(baris transaksi) per produk
```

### Output yang dihasilkan:
```
data/data_preprocessed.csv
outputs/models/scaler.pkl
outputs/plots/boxplot_sebelum.png
outputs/plots/boxplot_sesudah.png
outputs/plots/log_transform.png
outputs/plots/korelasi_fitur.png
```

---

## 🔍 FASE 2 — Silhouette Score Method (Cari K Optimal)

**File:** `notebooks/fase2_silhouette_method.ipynb`

### Cara Kerja:

```
Untuk setiap K dari 2 hingga 10:
    1. Latih KMeans(n_clusters=K, init='k-means++')
    2. Hitung Silhouette Score → nilai makin tinggi makin baik
    3. Hitung Inertia (WCSS) → untuk Elbow Method

K Optimal = K dengan Silhouette Score TERTINGGI
```

### Rumus Silhouette Score per sampel:

```
s(i) = (b(i) - a(i)) / max(a(i), b(i))

Keterangan:
  a(i) = rata-rata jarak ke semua titik dalam cluster yang sama
  b(i) = rata-rata jarak ke semua titik di cluster terdekat (bukan cluster sendiri)

Rentang: -1 hingga +1
  ≥ 0.71 = Sangat Kuat
  0.51–0.70 = Cukup Kuat
  0.26–0.50 = Lemah
  < 0.25 = Tidak Bermakna
```

### Output:
```
data/hasil_k_optimal.csv
outputs/models/k_optimal.pkl
outputs/plots/silhouette_elbow.png
```

---

## 🤖 FASE 3 — Training K-Means + Labeling Cluster

**File:** `notebooks/fase3_kmeans_model.ipynb`

### Parameter KMeans yang digunakan:

```python
KMeans(
    n_clusters   = K_OPTIMAL,  # dari fase 2
    init         = 'k-means++', # inisialisasi lebih cerdas dari random
    n_init       = 10,           # ulangi 10x, ambil hasil terbaik
    max_iter     = 300,          # batas iterasi per run
    random_state = 42            # reproducibility
)
```

### Mekanisme Labeling Cluster (Dinamis):

```
1. Hitung rata-rata total_qty per cluster
2. Urutkan cluster dari nilai tertinggi ke terendah
3. Assign label:
   - Rank 1 (total_qty terbesar)  → Fast-Moving  🔴
   - Rank 2 (total_qty menengah)  → Medium-Moving 🟠
   - Rank 3 (total_qty terkecil)  → Slow-Moving  🔵
```

> Labeling bersifat **dinamis** — bekerja untuk K=2, K=3, maupun K>3

### Output:
```
data/data_clustered.csv
data/ringkasan_cluster.csv
outputs/models/kmeans_model.pkl
```

---

## 📊 FASE 4 — Evaluasi Cluster

**File:** `notebooks/fase4_evaluasi.ipynb`

### Dua Metrik Evaluasi:

#### 1. Silhouette Score (Global)

```python
from sklearn.metrics import silhouette_score
sil = silhouette_score(X, labels)
# Semakin mendekati +1 = semakin baik
```

#### 2. Davies-Bouldin Index (DBI)

```python
from sklearn.metrics import davies_bouldin_score
dbi = davies_bouldin_score(X, labels)
# Semakin mendekati 0 = semakin baik
```

#### Rumus DBI:

```
DBI = (1/K) × Σ max_{j≠i} [ (s_i + s_j) / d(c_i, c_j) ]

Keterangan:
  s_i      = rata-rata jarak titik ke centroid cluster i (scatter)
  d(c_i,cj)= jarak antar centroid cluster i dan j
```

### Tabel Interpretasi DBI:

| Nilai DBI | Kualitas Cluster |
|-----------|-----------------|
| 0.0 – 0.5 | Sangat Baik ⭐⭐⭐ |
| 0.5 – 1.0 | Baik ⭐⭐ |
| 1.0 – 1.5 | Cukup ⭐ |
| > 1.5 | Kurang Baik ⚠️ |

### Output:
```
outputs/models/evaluasi_hasil.pkl
outputs/plots/silhouette_plot.png
```

---

## 📈 FASE 5 — Visualisasi

**File:** `notebooks/fase5_visualisasi.ipynb`

### Daftar Visualisasi:

| Plot | Fungsi |
|------|--------|
| Scatter 2D (QTY vs Frekuensi) | Lihat pemisahan cluster |
| Scatter 2D (QTY vs Nilai) | Lihat pemisahan cluster dari sisi nilai |
| Scatter 3D | Gabungan 3 fitur sekaligus |
| Bar Chart distribusi | Jumlah produk per segmen |
| Pie Chart | Proporsi persentase segmen |
| Heatmap | Profil rata-rata fitur per cluster |
| Silhouette Plot | Distribusi skor per produk per cluster |
| Gauge Silhouette | Visual kualitas global |
| Bar evaluasi per cluster | Silhouette per segmen |

### Output:
```
outputs/plots/scatter_2d.png
outputs/plots/scatter_3d.png
outputs/plots/distribusi_segmen.png
outputs/plots/heatmap_cluster.png
outputs/plots/evaluasi_cluster.png
```

---

## 🌐 FASE 6 — Streamlit Web App

**File:** `streamlit_app/app.py`

### Cara Menjalankan:

```bash
# Pastikan virtual environment aktif
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

# Jalankan aplikasi
streamlit run streamlit_app/app.py
```

Browser akan otomatis terbuka di `http://localhost:8501`

### Fitur Aplikasi Web:

| Tab | Fitur |
|-----|-------|
| 📤 Upload Data | Upload `.xlsx`/`.csv`, preview, statistik, boxplot |
| 🔍 Cari K Optimal | Otomatis (Silhouette) atau manual, grafik interaktif |
| 🤖 Hasil Segmentasi | Scatter plot, bar, pie, metrik per segmen |
| 📊 Evaluasi Cluster | Silhouette plot, heatmap, DBI, interpretasi |
| 📋 Detail Produk | Tabel produk per segmen + download Excel |

### Alur Penggunaan Aplikasi:

```
1. Buka Tab "Upload Data"
   └── Upload file 2021.xlsx
   └── Lihat preview & statistik
   └── Tunggu preprocessing otomatis

2. Buka Tab "Cari K Optimal"
   └── Pilih mode Otomatis atau Manual di sidebar
   └── Lihat grafik Silhouette & Elbow
   └── K optimal ditentukan otomatis

3. Buka Tab "Hasil Segmentasi"
   └── Model langsung ditraining
   └── Lihat scatter plot, bar, pie interaktif

4. Buka Tab "Evaluasi Cluster"
   └── Lihat Silhouette Score & DBI
   └── Baca interpretasi otomatis

5. Buka Tab "Detail Produk"
   └── Filter per segmen
   └── Download Excel hasil segmentasi
```

---

## ❓ TROUBLESHOOTING

### Error: `ModuleNotFoundError`
```bash
# Pastikan venv aktif, lalu install ulang
pip install -r requirements.txt
```

### Error: Kernel tidak muncul di VS Code
```bash
python -m ipykernel install --user --name=venv --display-name "Python (kmeans_farmasi)"
# Restart VS Code
```

### Error: `FileNotFoundError: ../data/2021.xlsx`
```
Pastikan file 2021.xlsx sudah dicopy ke folder: kmeans_farmasi/data/
```

### Error saat menjalankan Streamlit: `Address already in use`
```bash
streamlit run streamlit_app/app.py --server.port 8502
```

### Streamlit tidak terbuka otomatis
```
Buka browser manual dan akses: http://localhost:8501
```

---

## 📌 Catatan Penting

- **Urutan notebook wajib diikuti:** FASE 1 → 2 → 3 → 4 → 5
- Setiap fase menyimpan file output yang dibaca fase berikutnya
- Streamlit app (FASE 6) melakukan semua proses secara **otomatis** saat file diupload
- Model `kmeans_model.pkl` dan `scaler.pkl` tersimpan di `outputs/models/` untuk reuse

---

*Proyek: Implementasi Algoritma K-Means Untuk Segmentasi Produk Farmasi Dengan Uji Validitas Cluster*  
*Dataset: SOHO Global Health 2021 — 255.546 baris, 3.147 produk unik*
