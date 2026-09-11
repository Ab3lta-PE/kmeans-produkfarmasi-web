#  Implementasi Algoritma K-Means Untuk Segmentasi Produk Farmasi
## Dengan Uji Validitas Cluster (Silhouette Score & Davies-Bouldin Index)

---

## Struktur Folder Proyek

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
