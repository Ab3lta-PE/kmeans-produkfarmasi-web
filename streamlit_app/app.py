"""
====================================================================
STREAMLIT APP — Segmentasi Produk Farmasi K-Means
SOHO Global Health | Implementasi K-Means Clustering
Dengan Uji Validitas Cluster (Silhouette Score & DBI)
====================================================================
Jalankan: streamlit run streamlit_app/app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
import io
import warnings
warnings.filterwarnings('ignore')

from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import silhouette_score, silhouette_samples, davies_bouldin_score

# ─── Konfigurasi Halaman ───────────────────────────────────────────────────────
st.set_page_config(
    page_title  = 'Segmentasi Produk — SOHO Global Health',
    page_icon   = '',
    layout      = 'wide',
    initial_sidebar_state = 'expanded'
)

# ─── CSS Kustom ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
#MainMenu          { visibility: hidden !important; }
header[data-testid="stHeader"] { background: transparent !important; }
.stDeployButton    { display: none !important; }
button[title="View app in Streamlit Community Cloud"] { display: none !important; }
[data-testid="stToolbar"]  { display: none !important; }
[data-testid="manage-app-button"] { display: none !important; }
footer             { visibility: hidden !important; }

.navbar {
    position: fixed; top: 0; left: 0; right: 0; height: 52px;
    background: linear-gradient(90deg, #0D47A1 0%, #1565C0 60%, #0288D1 100%);
    display: flex; align-items: center; justify-content: space-between;
    padding: 0 28px; z-index: 9999;
    box-shadow: 0 2px 8px rgba(0,0,0,0.25);
}
.navbar-left { display: flex; align-items: center; gap: 12px; }
.navbar-pill {
    background: rgba(255,255,255,0.15); border-radius: 20px;
    padding: 4px 14px; font-size: 11px; color: #E3F2FD; letter-spacing: 0.5px;
}
.navbar-title { font-size: 14px; font-weight: 600; color: #FFFFFF; letter-spacing: 0.3px; }
.navbar-right { display: flex; align-items: center; gap: 10px; }
.soho-brand   { display: flex; align-items: center; gap: 8px; }
.soho-logo-box {
    width: 34px; height: 34px; background: #FFFFFF; border-radius: 8px;
    display: flex; align-items: center; justify-content: center;
    font-size: 16px; font-weight: 900; color: #0D47A1;
    letter-spacing: -1px; line-height: 1;
}
.soho-text  { display: flex; flex-direction: column; line-height: 1.1; }
.soho-name  { font-size: 14px; font-weight: 700; color: #FFFFFF; letter-spacing: 0.5px; }
.soho-sub   { font-size: 10px; color: #B3D4F5; letter-spacing: 0.3px; }
.block-container { padding-top: 68px !important; }

.page-header {
    border-left: 5px solid #1565C0; padding: 14px 20px;
    background: linear-gradient(135deg, #E3F2FD 0%, #F8FBFF 100%);
    border-radius: 0 10px 10px 0; margin-bottom: 1.5rem;
}
.page-header h1 { font-size: 1.7rem; font-weight: 700; color: #0D47A1; margin: 0 0 4px 0; }
.page-header p  { font-size: 0.88rem; color: #546E7A; margin: 0; }

[data-testid="stSidebar"] { background: #0D1B2A !important; }
[data-testid="stSidebar"] * { color: #CFD8DC !important; }
[data-testid="stSidebar"] h3 { color: #90CAF9 !important; }
.sidebar-brand {
    background: linear-gradient(135deg, #1565C0, #0288D1);
    border-radius: 10px; padding: 16px; text-align: center; margin-bottom: 8px;
}
.sidebar-brand-name { font-size: 1.25rem; font-weight: 800; color: #FFFFFF; letter-spacing: 2px; }
.sidebar-brand-sub  { font-size: 0.7rem; color: #B3D4F5; margin-top: 2px; letter-spacing: 0.5px; }
.sidebar-brand-divider {
    width: 40px; height: 2px; background: rgba(255,255,255,0.4);
    margin: 8px auto 0; border-radius: 2px;
}
.metric-card {
    border-radius: 10px; padding: 16px; border-left: 5px solid;
    text-align: center; margin-bottom: 8px;
}
.fast   { background: #FFF5F5; border-color: #F44336; }
.medium { background: #FFF8F0; border-color: #FF9800; }
.slow   { background: #F0F7FF; border-color: #2196F3; }
.metric-card h3 { margin: 0 0 4px; font-size: 0.85rem; color: #546E7A; }
.metric-card h2 { margin: 0 0 2px; font-size: 1.8rem; font-weight: 700; color: #1A237E; }
.metric-card p  { margin: 0; font-size: 0.8rem; color: #78909C; }
button[data-baseweb="tab"] {
    font-size: 13px !important; font-weight: 600 !important; padding: 8px 18px !important;
}
</style>

<div class="navbar">
  <div class="navbar-left">
    <span class="navbar-title">Segmentasi Produk Farmasi</span>
    <span class="navbar-pill">K-Means Clustering</span>
  </div>
  <div class="navbar-right">
    <div class="soho-brand">
      <div class="soho-logo-box">SG</div>
      <div class="soho-text">
        <span class="soho-name">SOHO GLOBAL</span>
        <span class="soho-sub">HEALTH</span>
      </div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

# ─── Konstanta ─────────────────────────────────────────────────────────────────
FEATURES     = ['log_total_qty', 'log_total_nilai', 'log_frekuensi']
LABEL_ORDER  = ['Fast-Moving', 'Medium-Moving', 'Slow-Moving']
LABEL_COLORS = {'Fast-Moving': '#F44336', 'Medium-Moving': '#FF9800', 'Slow-Moving': '#2196F3'}


# ══════════════════════════════════════════════════════════════════════════════
#  FUNGSI PREPROCESSING
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_data(show_spinner=False)
def preprocess(df_raw: pd.DataFrame):
    """
    Agregasi → Deteksi Outlier (Boxplot) → Log Transform → Boxplot Log → Normalisasi
    (Tanpa IQR Capping)
    """
    df = df_raw.copy()
    df.drop_duplicates(inplace=True)
    if 'KOTA' in df.columns:
        df['KOTA'].fillna('TIDAK DIKETAHUI', inplace=True)
    if 'CHANEL' in df.columns:
        df['CHANEL'].fillna(df['CHANEL'].mode()[0], inplace=True)
    df = df[df['QTY'] > 0].copy()
    df['NILAI_TRANSAKSI'] = df['QTY'] * df['HARGA DASAR']

    df_agg = df.groupby('NAMA PRODUK').agg(
        total_qty   = ('QTY',            'sum'),
        total_nilai = ('NILAI_TRANSAKSI', 'sum'),
        frekuensi   = ('NAMA PRODUK',     'count')
    ).reset_index()

    df_agg_raw  = df_agg[['total_qty', 'total_nilai', 'frekuensi']].copy()

    for feat in ['total_qty', 'total_nilai', 'frekuensi']:
        df_agg[f'log_{feat}'] = np.log1p(df_agg[feat])

    df_log_vals = df_agg[['log_total_qty', 'log_total_nilai', 'log_frekuensi']].copy()

    scaler    = MinMaxScaler()
    df_scaled = df_agg.copy()
    df_scaled[FEATURES] = scaler.fit_transform(df_agg[FEATURES])

    return df_scaled, scaler, df_agg_raw, df_log_vals


# ── Boxplot deteksi outlier ────────────────────────────────────────────────────
def buat_boxplot_outlier(df_agg_raw: pd.DataFrame) -> plt.Figure:
    feats  = ['total_qty', 'total_nilai', 'frekuensi']
    labels = ['Total QTY', 'Total Nilai (Rp)', 'Frekuensi Transaksi']
    colors = ['#2196F3', '#4CAF50', '#FF9800']

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), facecolor='white')
    fig.suptitle('Boxplot Deteksi Outlier — Nilai Asli (Setelah Agregasi)',
                 fontsize=13, fontweight='bold', y=1.02)

    for ax, feat, lbl, col in zip(axes, feats, labels, colors):
        ax.boxplot(df_agg_raw[feat].dropna().values, patch_artist=True,
                   boxprops     = dict(facecolor=col, alpha=0.65, linewidth=1.5),
                   medianprops  = dict(color='red', linewidth=2.5),
                   whiskerprops = dict(color='#333333', linewidth=1.5),
                   capprops     = dict(color='#333333', linewidth=1.5),
                   flierprops   = dict(marker='o', markerfacecolor=col,
                                       markersize=3, alpha=0.4, markeredgewidth=0))
        Q1  = df_agg_raw[feat].quantile(0.25)
        Q3  = df_agg_raw[feat].quantile(0.75)
        IQR = Q3 - Q1
        n_out = ((df_agg_raw[feat] < Q1-1.5*IQR) |
                 (df_agg_raw[feat] > Q3+1.5*IQR)).sum()
        med = df_agg_raw[feat].median()
        ax.set_title(f'Deteksi Outlier — {lbl}\n({n_out} outlier terdeteksi)',
                     fontweight='bold', fontsize=10, pad=8)
        ax.set_ylabel('Nilai', fontsize=9)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x:,.0f}'))
        ax.tick_params(axis='x', which='both', bottom=False, labelbottom=False)
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        ax.set_facecolor('#FAFAFA')
        ax.text(1.32, med,
                f'Median: {med:,.0f}\nQ1: {Q1:,.0f}\nQ3: {Q3:,.0f}\nOutlier: {n_out}',
                transform=ax.get_yaxis_transform(), fontsize=7.5, va='center',
                color='#444444',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                          alpha=0.8, edgecolor='none'))
    plt.tight_layout()
    return fig


# ── Boxplot setelah log ────────────────────────────────────────────────────────
def buat_boxplot_log(df_log_vals: pd.DataFrame) -> plt.Figure:
    feats  = ['log_total_qty', 'log_total_nilai', 'log_frekuensi']
    labels = ['Log Total QTY', 'Log Total Nilai', 'Log Frekuensi']
    colors = ['#2196F3', '#4CAF50', '#FF9800']

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), facecolor='white')
    fig.suptitle('Boxplot Setelah Log Transformation — Distribusi Lebih Merata',
                 fontsize=13, fontweight='bold', y=1.02)

    for ax, feat, lbl, col in zip(axes, feats, labels, colors):
        ax.boxplot(df_log_vals[feat].dropna().values, patch_artist=True,
                   boxprops     = dict(facecolor=col, alpha=0.65, linewidth=1.5),
                   medianprops  = dict(color='red', linewidth=2.5),
                   whiskerprops = dict(color='#333333', linewidth=1.5),
                   capprops     = dict(color='#333333', linewidth=1.5),
                   flierprops   = dict(marker='o', markerfacecolor=col,
                                       markersize=3, alpha=0.4, markeredgewidth=0))
        Q1  = df_log_vals[feat].quantile(0.25)
        Q3  = df_log_vals[feat].quantile(0.75)
        IQR = Q3 - Q1
        n_out = ((df_log_vals[feat] < Q1-1.5*IQR) |
                 (df_log_vals[feat] > Q3+1.5*IQR)).sum()
        med = df_log_vals[feat].median()
        ax.set_title(f'Setelah Log — {lbl}\n({n_out} outlier tersisa)',
                     fontweight='bold', fontsize=10, pad=8)
        ax.set_ylabel('Nilai Log', fontsize=9)
        ax.tick_params(axis='x', which='both', bottom=False, labelbottom=False)
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        ax.set_facecolor('#FAFAFA')
        ax.text(1.32, med,
                f'Median: {med:.3f}\nQ1: {Q1:.3f}\nQ3: {Q3:.3f}\nOutlier: {n_out}',
                transform=ax.get_yaxis_transform(), fontsize=7.5, va='center',
                color='#444444',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                          alpha=0.8, edgecolor='none'))
    plt.tight_layout()
    return fig


# ══════════════════════════════════════════════════════════════════════════════
#  FUNGSI CLUSTERING — TANPA @st.cache_data agar data selalu fresh
# ══════════════════════════════════════════════════════════════════════════════
def run_kmeans(X: np.ndarray, k: int):
    """Training K-Means, return model + labels numpy array."""
    km = KMeans(n_clusters=k, init='k-means++', n_init=15,
                random_state=42, max_iter=500)
    labels = km.fit_predict(X)
    return km, labels


def label_clusters(df_prep: pd.DataFrame, labels: np.ndarray, k: int) -> pd.DataFrame:
    """Assign Fast/Medium/Slow label berdasarkan ranking rata-rata total_qty."""
    df = df_prep.copy()
    df['cluster_raw'] = labels

    profile = df.groupby('cluster_raw')['total_qty'].mean().reset_index()
    ranked  = profile.sort_values('total_qty', ascending=False).reset_index(drop=True)

    if k == 3:
        names = ['Fast-Moving', 'Medium-Moving', 'Slow-Moving']
    elif k == 2:
        names = ['Fast-Moving', 'Slow-Moving']
    else:
        names = [f'Tier-{i+1}' for i in range(k)]
        names[0], names[-1] = 'Fast-Moving', 'Slow-Moving'

    cmap = {row['cluster_raw']: names[i] for i, row in ranked.iterrows()}
    df['label_cluster'] = df['cluster_raw'].map(cmap)
    return df


# ══════════════════════════════════════════════════════════════════════════════
#  GRAFIK TAB 3 — MATPLOTLIB (ganti Plotly agar tidak kosong)
# ══════════════════════════════════════════════════════════════════════════════
def buat_scatter_cluster(df_result: pd.DataFrame) -> plt.Figure:
    """Scatter plot 2D hasil cluster menggunakan matplotlib."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), facecolor='white')

    pairs = [
        ('log_total_qty', 'log_frekuensi',  'Log Total QTY', 'Log Frekuensi',   'QTY vs Frekuensi'),
        ('log_total_qty', 'log_total_nilai', 'Log Total QTY', 'Log Total Nilai', 'QTY vs Nilai Transaksi'),
    ]

    for ax, (fx, fy, xl, yl, title) in zip(axes, pairs):
        for lbl in [l for l in LABEL_ORDER if l in df_result['label_cluster'].unique()]:
            mask = df_result['label_cluster'] == lbl
            ax.scatter(df_result.loc[mask, fx],
                       df_result.loc[mask, fy],
                       c=LABEL_COLORS[lbl], label=lbl,
                       s=20, alpha=0.55, edgecolors='none')
        ax.set_xlabel(xl, fontsize=11)
        ax.set_ylabel(yl, fontsize=11)
        ax.set_title(title, fontweight='bold', fontsize=12)
        ax.legend(title='Segmen', fontsize=9, title_fontsize=10)
        ax.grid(alpha=0.3, linestyle='--')
        ax.set_facecolor('#FAFAFA')

    fig.suptitle('Scatter Plot — Segmentasi Fast / Medium / Slow-Moving (K=3)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig


def buat_distribusi_cluster(df_result: pd.DataFrame) -> plt.Figure:
    """Bar chart + Pie chart distribusi produk per segmen."""
    avail = [l for l in LABEL_ORDER if l in df_result['label_cluster'].unique()]
    counts = df_result['label_cluster'].value_counts().reindex(avail, fill_value=0)
    total  = counts.sum()
    pcts   = counts / total * 100
    colors = [LABEL_COLORS[l] for l in counts.index]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6), facecolor='white')

    # ── Bar Chart ─────────────────────────────────────────────────────────────
    bars = axes[0].bar(counts.index, counts.values,
                       color=colors, edgecolor='white', linewidth=1.5, width=0.5)
    for bar, v, p in zip(bars, counts.values, pcts.values):
        axes[0].text(bar.get_x() + bar.get_width()/2,
                     bar.get_height() + total * 0.01,
                     f'{v:,} produk\n({p:.1f}%)',
                     ha='center', fontweight='bold', fontsize=11)
    axes[0].set_title('Jumlah Produk per Segmen Penjualan',
                      fontweight='bold', fontsize=13)
    axes[0].set_xlabel('Segmen')
    axes[0].set_ylabel('Jumlah Produk')
    axes[0].yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))
    axes[0].set_ylim(0, counts.max() * 1.25)
    axes[0].grid(axis='y', alpha=0.3, linestyle='--')
    axes[0].set_facecolor('#FAFAFA')

    # ── Pie Chart ─────────────────────────────────────────────────────────────
    wedges, texts, autotexts = axes[1].pie(
        counts.values,
        labels      = counts.index,
        colors      = colors,
        autopct     = '%1.1f%%',
        startangle  = 140,
        pctdistance = 0.72,
        wedgeprops  = dict(edgecolor='white', linewidth=2.5)
    )
    for at in autotexts:
        at.set_fontweight('bold')
        at.set_fontsize(12)
    axes[1].set_title('Proporsi Segmentasi 3 Label',
                      fontweight='bold', fontsize=13)

    fig.suptitle(f'Distribusi Segmentasi: Fast / Medium / Slow-Moving  '
                 f'(Total: {total:,} produk)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig


def buat_profil_cluster(df_result: pd.DataFrame) -> plt.Figure:
    """Bar chart rata-rata fitur asli per cluster."""
    avail        = [l for l in LABEL_ORDER if l in df_result['label_cluster'].unique()]
    raw_feats    = ['total_qty', 'total_nilai', 'frekuensi']
    raw_labels_f = ['Rata-rata Total QTY', 'Rata-rata Total Nilai (Rp)', 'Rata-rata Frekuensi']
    colors       = ['#2196F3', '#4CAF50', '#FF9800']

    profile = df_result.groupby('label_cluster')[raw_feats].mean().reindex(avail)

    fig, axes = plt.subplots(1, 3, figsize=(17, 5), facecolor='white')
    fig.suptitle('Profil Rata-rata Fitur per Cluster (Nilai Asli)',
                 fontsize=14, fontweight='bold')

    for ax, feat, title_f, col in zip(axes, raw_feats, raw_labels_f, colors):
        vals  = profile[feat].values
        clrs  = [LABEL_COLORS[l] for l in avail]
        bars  = ax.bar(avail, vals, color=clrs, edgecolor='white',
                       linewidth=1.5, width=0.5)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() * 1.02,
                    f'{v:,.1f}', ha='center', fontweight='bold', fontsize=10)
        ax.set_title(title_f, fontweight='bold', fontsize=11)
        ax.set_xlabel('Segmen')
        ax.set_ylabel('Nilai Rata-rata')
        ax.yaxis.set_major_formatter(
            mticker.FuncFormatter(lambda x, _: f'{x:,.0f}'))
        ax.set_ylim(0, max(vals) * 1.25)
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        ax.set_facecolor('#FAFAFA')

    plt.tight_layout()
    return fig


# ══════════════════════════════════════════════════════════════════════════════
#  FUNGSI K OPTIMAL
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_data(show_spinner=False)
def find_k_optimal(_X: np.ndarray, k_max: int = 10):
    sil_scores, inertias = [], []
    X = np.array(_X)
    for k in range(2, k_max + 1):
        km = KMeans(n_clusters=k, init='k-means++', n_init=10,
                    random_state=42, max_iter=300)
        lbls = km.fit_predict(X)
        sil_scores.append(silhouette_score(X, lbls))
        inertias.append(km.inertia_)
    k_optimal = np.argmax(sil_scores) + 2
    return list(range(2, k_max + 1)), sil_scores, inertias, k_optimal


# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
        <div class="sidebar-brand-name">SOHO GLOBAL</div>
        <div class="sidebar-brand-sub">HEALTH</div>
        <div class="sidebar-brand-divider"></div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('### Pengaturan')
    k_mode   = st.radio('Metode pemilihan K',
                        ['Otomatis (Silhouette)', 'Manual'], index=1)
    k_manual = st.slider('K Manual (3 = Fast/Medium/Slow)', 2, 10, 3,
                         disabled=(k_mode == 'Otomatis (Silhouette)'))
    k_max    = st.slider('Batas maksimal K (otomatis)', 5, 15, 10,
                         disabled=(k_mode != 'Otomatis (Silhouette)'))
    st.markdown('---')
    st.markdown('### Tentang Aplikasi')
    st.info(
        'Implementasi **K-Means Clustering** untuk segmentasi produk '
        'farmasi SOHO Global Health menjadi **Fast**, **Medium**, dan '
        '**Slow Moving**.\n\nEvaluasi: **Silhouette Score** & **DBI**.'
    )
    st.caption('Proyek: Implementasi K-Means\nSegmentasi Produk Farmasi')


# ══════════════════════════════════════════════════════════════════════════════
#  HEADER
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="page-header">
  <h1>Segmentasi Produk Farmasi</h1>
  <p>Implementasi Algoritma K-Means dengan Validitas Cluster &mdash;
     Silhouette Score &amp; Davies-Bouldin Index &nbsp;|&nbsp;
     SOHO Global Health 2021</p>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    'Upload Data', 'Cari K Optimal',
    'Hasil Segmentasi', 'Evaluasi Cluster', 'Detail Produk'
])


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 1 — UPLOAD DATA
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown('## Upload Dataset Penjualan Farmasi')
    st.markdown('**Format:** `.xlsx` atau `.csv` &nbsp;|&nbsp; '
                '**Kolom wajib:** `NAMA PRODUK`, `QTY`, `HARGA DASAR`')

    uploaded_file = st.file_uploader('Pilih file Excel atau CSV',
                                     type=['xlsx', 'csv'])

    if uploaded_file:
        with st.spinner('Membaca data...'):
            if uploaded_file.name.endswith('.xlsx'):
                df_raw = pd.read_excel(uploaded_file)
            else:
                df_raw = pd.read_csv(uploaded_file)
        st.session_state['df_raw'] = df_raw

        c1, c2, c3, c4 = st.columns(4)
        c1.metric('Total Baris',   f'{len(df_raw):,}')
        c2.metric('Total Kolom',   df_raw.shape[1])
        c3.metric('Produk Unik',   f'{df_raw["NAMA PRODUK"].nunique():,}')
        c4.metric('Missing Value', df_raw.isnull().sum().sum())

        st.markdown('### Preview Data (5 baris pertama)')
        st.dataframe(df_raw.head(), use_container_width=True)

        with st.spinner('Preprocessing: cleaning → agregasi → log transform → normalisasi...'):
            df_prep, scaler, df_agg_raw, df_log_vals = preprocess(df_raw)
            st.session_state['df_prep']     = df_prep
            st.session_state['scaler']      = scaler
            st.session_state['df_agg_raw']  = df_agg_raw
            st.session_state['df_log_vals'] = df_log_vals
            st.session_state['X']           = df_prep[FEATURES].values
            # Reset hasil clustering saat data baru diupload
            for key in ['df_result', 'kmeans_model', 'raw_labels', 'k_optimal']:
                st.session_state.pop(key, None)

        st.success(f'Preprocessing selesai! **{len(df_prep):,}** produk siap dicluster.')

        st.markdown("""
        <div style="background:#E3F2FD;border-radius:8px;padding:12px 18px;
                    margin-bottom:16px;border-left:4px solid #1565C0">
        <b style="color:#0D47A1">Alur Preprocessing:</b><br>
        <span style="color:#546E7A;font-size:0.88rem">
        Agregasi per Produk &rarr; Deteksi Outlier (Boxplot) &rarr;
        Log Transformation (log1p) &rarr; Boxplot Setelah Log &rarr; Min-Max Normalization
        </span></div>
        """, unsafe_allow_html=True)

        st.markdown('### Statistik Fitur Utama (Setelah Agregasi)')
        stat_cols = st.columns(3)
        for sc, (feat, lbl, col) in zip(stat_cols, [
            ('total_qty',   'Total QTY',       '#2196F3'),
            ('total_nilai', 'Total Nilai (Rp)', '#4CAF50'),
            ('frekuensi',   'Frekuensi',        '#FF9800')
        ]):
            with sc:
                st.markdown(
                    f'<div style="background:#F8F9FA;border-left:4px solid {col};'
                    f'padding:12px;border-radius:0 8px 8px 0">'
                    f'<b style="color:{col}">{lbl}</b><br>'
                    f'<small>Min: {df_agg_raw[feat].min():,.1f} &nbsp;|&nbsp; '
                    f'Max: {df_agg_raw[feat].max():,.1f}</small><br>'
                    f'<small>Mean: {df_agg_raw[feat].mean():,.1f} &nbsp;|&nbsp; '
                    f'Median: {df_agg_raw[feat].median():,.1f}</small></div>',
                    unsafe_allow_html=True)

        st.markdown('### Boxplot Deteksi Outlier — Nilai Asli Setelah Agregasi')
        st.caption('Titik di luar whisker = outlier terdeteksi. Tidak dilakukan capping.')
        with st.spinner('Membuat boxplot...'):
            fig1 = buat_boxplot_outlier(df_agg_raw)
            st.pyplot(fig1, use_container_width=True)
            plt.close(fig1)

        st.markdown('### Boxplot Setelah Log Transformation')
        st.caption('Log1p mereduksi skewness dan memperkecil pengaruh outlier secara alami.')
        with st.spinner('Membuat boxplot log...'):
            fig2 = buat_boxplot_log(df_log_vals)
            st.pyplot(fig2, use_container_width=True)
            plt.close(fig2)

        st.markdown('### Distribusi Histogram Setelah Log Transformation')
        fig_hist, axes_hist = plt.subplots(1, 3, figsize=(16, 4), facecolor='white')
        for ax, feat_r, lbl, col in zip(axes_hist,
            ['total_qty', 'total_nilai', 'frekuensi'],
            ['Log Total QTY', 'Log Total Nilai', 'Log Frekuensi'],
            ['#2196F3', '#4CAF50', '#FF9800']
        ):
            log_vals = np.log1p(df_agg_raw[feat_r].values)
            ax.hist(log_vals, bins=50, color=col, alpha=0.75,
                    edgecolor='white', linewidth=0.5)
            ax.set_title(lbl, fontweight='bold', fontsize=11)
            ax.set_xlabel('Nilai Log')
            ax.set_ylabel('Frekuensi')
            ax.grid(axis='y', alpha=0.3, linestyle='--')
            ax.set_facecolor('#FAFAFA')
            mean_v = log_vals.mean()
            ax.axvline(mean_v, color='red', linestyle='--', linewidth=1.5,
                       label=f'Mean = {mean_v:.2f}')
            ax.legend(fontsize=9)
        fig_hist.suptitle('Histogram Log Transformation (log1p)',
                          fontsize=13, fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig_hist, use_container_width=True)
        plt.close(fig_hist)
    else:
        st.info('Silakan upload file data penjualan farmasi (.xlsx / .csv)')


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 2 — CARI K OPTIMAL
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown('## Menentukan K Optimal')

    if 'X' not in st.session_state:
        st.warning('Upload data terlebih dahulu di tab **Upload Data**.')
    else:
        X = st.session_state['X']

        if k_mode == 'Otomatis (Silhouette)':
            with st.spinner(f'Menghitung Silhouette Score K=2 sampai K={k_max}...'):
                k_range, sil_scores, inertias, k_opt = find_k_optimal(X, k_max)
            st.session_state['k_optimal'] = k_opt

            c1, c2 = st.columns(2)
            c1.metric('K Optimal', k_opt)
            c2.metric('Silhouette Score Tertinggi', f'{max(sil_scores):.4f}')

            tbl = pd.DataFrame({
                'K': k_range,
                'Silhouette Score': [round(s, 4) for s in sil_scores],
                'Inertia (WCSS)':   [round(i, 2) for i in inertias]
            })
            tbl['K Optimal?'] = tbl['K'].apply(
                lambda x: 'Optimal' if x == k_opt else '')
            st.dataframe(tbl, use_container_width=True, hide_index=True)

            fig = make_subplots(rows=1, cols=2,
                subplot_titles=[f'Silhouette Score (K={k_opt})', 'Elbow — Inertia'])
            bar_colors = ['#F44336' if k == k_opt else '#90CAF9' for k in k_range]
            fig.add_trace(go.Bar(x=k_range, y=sil_scores, marker_color=bar_colors,
                                 text=[f'{s:.3f}' for s in sil_scores],
                                 textposition='outside'), row=1, col=1)
            fig.add_vline(x=k_opt, line_dash='dash', line_color='red', row=1, col=1)
            fig.add_trace(go.Scatter(x=k_range, y=inertias, mode='lines+markers',
                                     marker=dict(size=8, color='#4CAF50'),
                                     line=dict(color='#4CAF50', width=2)),
                          row=1, col=2)
            fig.add_vline(x=k_opt, line_dash='dash', line_color='red', row=1, col=2)
            fig.update_layout(height=420, showlegend=False,
                               title_text='Penentuan K Optimal')
            fig.update_xaxes(title_text='Jumlah Cluster (K)', dtick=1)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.session_state['k_optimal'] = k_manual
            st.info(f'K manual dipilih : **K = {k_manual}**')


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 3 — HASIL SEGMENTASI (semua grafik pakai matplotlib)
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown('## Hasil Segmentasi K-Means')

    if 'k_optimal' not in st.session_state or 'df_prep' not in st.session_state:
        st.warning('Lengkapi tahap sebelumnya (Upload Data → Cari K Optimal).')
    else:
        df_prep = st.session_state['df_prep']
        k_opt   = st.session_state['k_optimal']
        X       = st.session_state['X']

        # Jalankan clustering (tanpa cache — selalu fresh)
        if 'df_result' not in st.session_state:
            with st.spinner(f'Training K-Means K={k_opt}...'):
                kmeans_model, raw_labels = run_kmeans(X, k_opt)
                df_result = label_clusters(df_prep, raw_labels, k_opt)
                st.session_state['df_result']    = df_result
                st.session_state['kmeans_model'] = kmeans_model
                st.session_state['raw_labels']   = raw_labels
        else:
            df_result  = st.session_state['df_result']
            raw_labels = st.session_state['raw_labels']

        st.success(f'Training selesai. K = {k_opt}')

        # ── Metric Cards ──────────────────────────────────────────────────────
        counts = df_result['label_cluster'].value_counts()
        avail  = [l for l in LABEL_ORDER if l in counts.index]
        cols   = st.columns(len(avail))
        for col_ui, label in zip(cols, avail):
            css_cls = label.split('-')[0].lower()
            cnt = int(counts.get(label, 0))
            pct = cnt / len(df_result) * 100
            with col_ui:
                st.markdown(
                    f'<div class="metric-card {css_cls}">'
                    f'<h3>{label}</h3><h2>{cnt:,}</h2>'
                    f'<p>produk ({pct:.1f}%)</p></div>',
                    unsafe_allow_html=True)

        st.markdown('---')

        # ── Scatter Plot ─────────────────────────────────────────────────────
        st.markdown('### Scatter Plot Cluster')
        with st.spinner('Membuat scatter plot...'):
            fig_scatter = buat_scatter_cluster(df_result)
            st.pyplot(fig_scatter, use_container_width=True)
            plt.close(fig_scatter)

        # ── Bar + Pie ─────────────────────────────────────────────────────────
        st.markdown('### Distribusi & Proporsi Segmentasi')
        with st.spinner('Membuat distribusi chart...'):
            fig_dist = buat_distribusi_cluster(df_result)
            st.pyplot(fig_dist, use_container_width=True)
            plt.close(fig_dist)

        # ── Profil rata-rata fitur ─────────────────────────────────────────────
        st.markdown('### Profil Rata-rata Fitur per Cluster')
        with st.spinner('Membuat profil cluster...'):
            fig_profil = buat_profil_cluster(df_result)
            st.pyplot(fig_profil, use_container_width=True)
            plt.close(fig_profil)


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 4 — EVALUASI CLUSTER
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown('## Evaluasi Kualitas Cluster')

    if 'raw_labels' not in st.session_state:
        st.warning('Jalankan segmentasi terlebih dahulu di tab **Hasil Segmentasi**.')
    else:
        X          = st.session_state['X']
        raw_labels = st.session_state['raw_labels']
        df_result  = st.session_state['df_result']

        sil_global      = silhouette_score(X, raw_labels)
        dbi_global      = davies_bouldin_score(X, raw_labels)
        sil_samples_arr = silhouette_samples(X, raw_labels)

        if   sil_global >= 0.71: kat_sil = 'Sangat Kuat'
        elif sil_global >= 0.51: kat_sil = 'Cukup Kuat'
        elif sil_global >= 0.26: kat_sil = 'Lemah'
        else:                    kat_sil = 'Tidak Bermakna'
        kat_dbi = 'Baik (DBI ≤ 1)' if dbi_global <= 1.0 else 'Kurang Baik'

        c1, c2, c3, c4 = st.columns(4)
        c1.metric('Silhouette Score',     f'{sil_global:.4f}')
        c2.metric('Kategori Silhouette',  kat_sil)
        c3.metric('Davies-Bouldin Index', f'{dbi_global:.4f}')
        c4.metric('Kategori DBI',         kat_dbi)
        st.markdown('---')

        # Silhouette Plot (matplotlib)
        st.markdown('### Silhouette Plot per Cluster')
        df_result = df_result.copy()
        df_result['sil_val'] = sil_samples_arr

        avail = [l for l in LABEL_ORDER if l in df_result['label_cluster'].unique()]
        fig_sil, ax_sil = plt.subplots(figsize=(12, 7), facecolor='white')
        y_lower = 10
        for cid in np.unique(raw_labels):
            mask   = raw_labels == cid
            csil   = np.sort(sil_samples_arr[mask])
            y_upper= y_lower + len(csil)
            lname  = df_result[df_result['cluster_raw'] == cid]['label_cluster'].iloc[0]
            ax_sil.fill_betweenx(np.arange(y_lower, y_upper), 0, csil,
                                 facecolor=LABEL_COLORS[lname], alpha=0.8,
                                 label=f'{lname}  (n={len(csil):,})')
            y_lower = y_upper + 10
        ax_sil.axvline(x=sil_global, color='navy', linestyle='--', linewidth=2.5,
                       label=f'Silhouette Global = {sil_global:.4f}')
        ax_sil.axvline(x=0, color='gray', linewidth=0.8)
        ax_sil.set_xlabel('Silhouette Score per Produk', fontsize=11)
        ax_sil.set_ylabel('Produk per Cluster', fontsize=11)
        ax_sil.set_title(
            f'Silhouette Plot — K=3  |  Score={sil_global:.4f}  |  DBI={dbi_global:.4f}',
            fontweight='bold', fontsize=13)
        ax_sil.legend(loc='upper right', fontsize=10)
        ax_sil.set_xlim(-0.15, 1.0)
        ax_sil.set_facecolor('#FAFAFA')
        plt.tight_layout()
        st.pyplot(fig_sil, use_container_width=True)
        plt.close(fig_sil)

        # Heatmap
        st.markdown('### Heatmap Profil Cluster')
        hmap = df_result.groupby('label_cluster')[FEATURES].mean()
        hmap.columns = ['Log Total QTY', 'Log Total Nilai', 'Log Frekuensi']
        fig_heat, ax_heat = plt.subplots(figsize=(9, 4), facecolor='white')
        sns.heatmap(hmap.reindex(avail), annot=True, fmt='.3f', cmap='RdYlGn',
                    linewidths=0.8, linecolor='white',
                    annot_kws={'fontsize': 12, 'fontweight': 'bold'},
                    cbar_kws={'label': 'Nilai rata-rata (0–1)'},
                    ax=ax_heat)
        ax_heat.set_title('Heatmap Profil Cluster — Fitur Ternormalisasi',
                          fontweight='bold', fontsize=13)
        ax_heat.set_ylabel('Segmen')
        plt.tight_layout()
        st.pyplot(fig_heat, use_container_width=True)
        plt.close(fig_heat)

        # ── Hitung DBI per cluster ─────────────────────────────────────────────
        from sklearn.metrics.pairwise import euclidean_distances

        cluster_ids  = np.unique(raw_labels)
        centroids, scatters = [], []
        for cid in cluster_ids:
            pts = X[raw_labels == cid]
            c   = pts.mean(axis=0)
            s   = np.mean(np.linalg.norm(pts - c, axis=1))
            centroids.append(c)
            scatters.append(s)
        centroids  = np.array(centroids)
        dist_mat   = euclidean_distances(centroids)
        dbi_per_c  = []
        for i in range(len(cluster_ids)):
            max_r = 0
            for j in range(len(cluster_ids)):
                if i != j:
                    r = (scatters[i] + scatters[j]) / dist_mat[i, j]
                    if r > max_r:
                        max_r = r
            dbi_per_c.append(max_r)

        # Map cluster_id ke label
        cid_to_label = {
            cid: df_result[df_result['cluster_raw'] == cid]['label_cluster'].iloc[0]
            for cid in cluster_ids
        }

        # ── Tabel gabungan Silhouette + DBI per cluster ────────────────────────
        st.markdown('### Tabel Evaluasi per Cluster — Silhouette Score & DBI')

        sil_per = df_result.groupby('label_cluster')['sil_val'].agg(
            Sil_Mean='mean', Sil_Median='median', Sil_Std='std',
            Sil_Min='min',   Sil_Max='max'
        ).round(4)

        dbi_rows = []
        for cid, dbi_val, scatter_val in zip(cluster_ids, dbi_per_c, scatters):
            lbl = cid_to_label[cid]
            dbi_rows.append({'label_cluster': lbl,
                             'DBI_per_cluster': round(dbi_val, 4),
                             'Scatter (si)':    round(scatter_val, 4)})
        dbi_df = pd.DataFrame(dbi_rows).set_index('label_cluster')

        eval_tbl = sil_per.join(dbi_df).reindex(avail).reset_index()
        eval_tbl.columns = ['Segmen',
                            'Sil Mean', 'Sil Median', 'Sil Std', 'Sil Min', 'Sil Max',
                            'DBI per Cluster', 'Scatter (si)']

        # Baris global
        global_row = pd.DataFrame([{
            'Segmen'         : '— Global —',
            'Sil Mean'       : round(sil_global, 4),
            'Sil Median'     : round(np.median(sil_samples_arr), 4),
            'Sil Std'        : round(np.std(sil_samples_arr), 4),
            'Sil Min'        : round(sil_samples_arr.min(), 4),
            'Sil Max'        : round(sil_samples_arr.max(), 4),
            'DBI per Cluster': round(dbi_global, 4),
            'Scatter (si)'   : round(np.mean(scatters), 4)
        }])
        eval_tbl_full = pd.concat([eval_tbl, global_row], ignore_index=True)

        # ── Warna baris per segmen ─────────────────────────────────────────────
        ROW_STYLE = {
            'Fast-Moving'  : ('background:#FFEBEE', 'color:#B71C1C', '#F44336'),
            'Medium-Moving': ('background:#FFF3E0', 'color:#E65100', '#FF9800'),
            'Slow-Moving'  : ('background:#E3F2FD', 'color:#0D47A1', '#2196F3'),
            '— Global —'   : ('background:#1565C0', 'color:#FFFFFF', '#FFFFFF'),
        }

        cols_html = ['Segmen','Sil Mean','Sil Median','Sil Std',
                     'Sil Min','Sil Max','DBI per Cluster','Scatter (si)']

        header_cells = ''.join(
            f'<th style="background:#0D47A1;color:#FFFFFF;padding:10px 14px;'
            f'text-align:{"left" if c=="Segmen" else "center"};'
            f'font-size:13px;border-bottom:2px solid #1976D2">{c}</th>'
            for c in cols_html
        )

        rows_html = ''
        for _, row in eval_tbl_full.iterrows():
            seg = row['Segmen']
            bg, fg, accent = ROW_STYLE.get(seg, ('background:#F5F5F5','color:#212121','#888'))
            is_global = seg == '— Global —'
            fw = 'bold' if is_global else 'normal'
            fs = '13px' if is_global else '13px'

            row_cells = f'''
            <td style="{bg};{fg};padding:10px 14px;font-weight:bold;
                       border-left:4px solid {accent};font-size:{fs}">{seg}</td>
            '''
            for c in cols_html[1:]:
                val = row[c]
                # Warna nilai: Sil negatif = merah, DBI tinggi = oranye
                val_color = fg
                if c in ['Sil Mean','Sil Median','Sil Min','Sil Max'] and not is_global:
                    val_color = 'color:#C62828' if float(val) < 0 else fg
                if c == 'DBI per Cluster' and not is_global:
                    val_color = 'color:#E65100' if float(val) > 1.0 else fg

                row_cells += (
                    f'<td style="{bg};{val_color};padding:10px 14px;'
                    f'text-align:center;font-weight:{fw};font-size:{fs}">'
                    f'{val:.4f}</td>'
                )
            rows_html += f'<tr>{row_cells}</tr>'

        html_table = f'''
        <div style="border-radius:10px;overflow:hidden;
                    box-shadow:0 2px 12px rgba(0,0,0,0.15);margin-bottom:8px">
          <table style="width:100%;border-collapse:collapse;font-family:sans-serif">
            <thead><tr>{header_cells}</tr></thead>
            <tbody>{rows_html}</tbody>
          </table>
        </div>
        '''
        st.markdown(html_table, unsafe_allow_html=True)

        st.markdown(
            '<small style="color:#90A4AE">'
            '<b>Sil Mean</b> = rata-rata Silhouette Score tiap produk dalam cluster &nbsp;|&nbsp; '
            '<b>DBI per Cluster</b> = nilai Davies-Bouldin tiap cluster (makin kecil makin baik) &nbsp;|&nbsp; '
            '<b>Scatter (si)</b> = rata-rata jarak titik ke centroid clusternya'
            '</small>',
            unsafe_allow_html=True
        )

        # ── Grafik Bar Perbandingan Silhouette & DBI per Cluster ──────────────
        st.markdown('### Grafik Perbandingan Silhouette Score & DBI per Cluster')
        fig_eval, axes_ev = plt.subplots(1, 2, figsize=(14, 5), facecolor='white')

        bar_colors = [LABEL_COLORS[l] for l in avail]
        sil_means  = [eval_tbl.loc[eval_tbl['Segmen']==l, 'Sil Mean'].values[0] for l in avail]
        dbi_vals   = [eval_tbl.loc[eval_tbl['Segmen']==l, 'DBI per Cluster'].values[0] for l in avail]

        # Bar Silhouette
        bars1 = axes_ev[0].bar(avail, sil_means, color=bar_colors,
                                edgecolor='white', linewidth=1.5, width=0.5)
        axes_ev[0].axhline(y=sil_global, color='navy', linestyle='--',
                           linewidth=2, label=f'Global = {sil_global:.4f}')
        for bar, v in zip(bars1, sil_means):
            axes_ev[0].text(bar.get_x() + bar.get_width()/2,
                            bar.get_height() + 0.005,
                            f'{v:.4f}', ha='center', fontweight='bold', fontsize=11)
        axes_ev[0].set_title(f'Silhouette Score per Cluster\n(Global = {sil_global:.4f}  |  {kat_sil})',
                             fontweight='bold', fontsize=11)
        axes_ev[0].set_ylabel('Silhouette Score')
        axes_ev[0].set_xlabel('Segmen')
        axes_ev[0].set_ylim(0, max(sil_means) * 1.25)
        axes_ev[0].legend(fontsize=9)
        axes_ev[0].grid(axis='y', alpha=0.3, linestyle='--')
        axes_ev[0].set_facecolor('#FAFAFA')

        # Bar DBI per cluster
        bars2 = axes_ev[1].bar(avail, dbi_vals, color=bar_colors,
                                edgecolor='white', linewidth=1.5, width=0.5)
        axes_ev[1].axhline(y=dbi_global, color='red', linestyle='--',
                           linewidth=2, label=f'Global = {dbi_global:.4f}')
        axes_ev[1].axhline(y=1.0, color='orange', linestyle=':', linewidth=1.5,
                           label='Batas Baik (DBI = 1.0)')
        for bar, v in zip(bars2, dbi_vals):
            axes_ev[1].text(bar.get_x() + bar.get_width()/2,
                            bar.get_height() + 0.01,
                            f'{v:.4f}', ha='center', fontweight='bold', fontsize=11)
        axes_ev[1].set_title(f'Davies-Bouldin Index per Cluster\n(Global = {dbi_global:.4f}  |  {kat_dbi})',
                             fontweight='bold', fontsize=11)
        axes_ev[1].set_ylabel('DBI Score')
        axes_ev[1].set_xlabel('Segmen')
        axes_ev[1].set_ylim(0, max(dbi_vals) * 1.3)
        axes_ev[1].legend(fontsize=9)
        axes_ev[1].grid(axis='y', alpha=0.3, linestyle='--')
        axes_ev[1].set_facecolor('#FAFAFA')

        plt.suptitle('Evaluasi Cluster K-Means (K=3) — Silhouette Score & Davies-Bouldin Index',
                     fontsize=13, fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig_eval, use_container_width=True)
        plt.close(fig_eval)

        # ── Gauge Silhouette global ────────────────────────────────────────────
        st.markdown('### Gauge Kualitas Silhouette Score Global')
        fig_gauge, ax_g = plt.subplots(figsize=(12, 2.5), facecolor='white')
        thresholds = [0.0, 0.25, 0.50, 0.70, 1.0]
        cat_lbls   = ['Tidak Bermakna\n(< 0.25)', 'Lemah\n(0.25–0.50)',
                      'Cukup Kuat\n(0.50–0.70)', 'Sangat Kuat\n(> 0.70)']
        cat_cols   = ['#FFCDD2', '#FFE0B2', '#C8E6C9', '#1B5E20']
        for lo, hi, col, lbl in zip(thresholds[:-1], thresholds[1:], cat_cols, cat_lbls):
            ax_g.barh(0, hi-lo, left=lo, color=col, height=0.6,
                      edgecolor='white', linewidth=2)
            ax_g.text((lo+hi)/2, 0, lbl, ha='center', va='center',
                      fontsize=9, fontweight='bold', color='#333333')
        ax_g.axvline(x=sil_global, color='navy', linewidth=6,
                     label=f'Score = {sil_global:.4f}  ({kat_sil})')
        ax_g.set_xlim(0, 1)
        ax_g.set_yticks([])
        ax_g.set_xlabel('Silhouette Score', fontsize=11)
        ax_g.set_title(f'Silhouette Score Global = {sil_global:.4f}  —  {kat_sil}',
                       fontweight='bold', fontsize=12)
        ax_g.legend(loc='upper left', fontsize=10)
        plt.tight_layout()
        st.pyplot(fig_gauge, use_container_width=True)
        plt.close(fig_gauge)

        # ── Kesimpulan ─────────────────────────────────────────────────────────
        st.markdown(f"""
        ---
        **Kesimpulan Evaluasi Cluster K-Means (K=3):**

        | Metrik | Nilai Global | Interpretasi |
        |--------|-------------|-------------|
        | Silhouette Score | **{sil_global:.4f}** | {kat_sil} — cluster cukup terpisah satu sama lain |
        | Davies-Bouldin Index | **{dbi_global:.4f}** | {kat_dbi} — cluster kompak dan terpisah |

        **Catatan:**
        - Silhouette Score mendekati **+1** = setiap produk sangat cocok dengan clusternya sendiri dan jauh dari cluster lain
        - DBI mendekati **0** = cluster semakin kompak (scatter kecil) dan semakin jauh antar centroid
        - DBI per cluster yang **lebih rendah** menandakan cluster tersebut lebih mudah dibedakan dari cluster tetangganya
        """)


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 5 — DETAIL PRODUK
# ══════════════════════════════════════════════════════════════════════════════
with tab5:
    st.markdown('## Detail Produk per Segmen')

    if 'df_result' not in st.session_state:
        st.warning('Jalankan segmentasi terlebih dahulu di tab **Hasil Segmentasi**.')
    else:
        df_result = st.session_state['df_result']

        cf1, cf2 = st.columns(2)
        with cf1:
            seg_filter = st.selectbox('Filter Segmen', ['Semua'] + LABEL_ORDER)
        with cf2:
            sort_by = st.selectbox('Urutkan berdasarkan',
                ['total_qty', 'total_nilai', 'frekuensi'],
                format_func=lambda x: {
                    'total_qty':   'Total QTY',
                    'total_nilai': 'Total Nilai',
                    'frekuensi':   'Frekuensi Transaksi'}[x])

        df_show = df_result.copy()
        if seg_filter != 'Semua':
            df_show = df_show[df_show['label_cluster'] == seg_filter]
        df_show = df_show.sort_values(sort_by, ascending=False).reset_index(drop=True)

        display_cols = ['NAMA PRODUK', 'total_qty', 'total_nilai',
                        'frekuensi', 'label_cluster']
        df_disp = df_show[display_cols].copy()
        df_disp.columns = ['Nama Produk', 'Total QTY', 'Total Nilai (Rp)',
                           'Frekuensi', 'Segmen']
        df_disp['Total Nilai (Rp)'] = df_disp['Total Nilai (Rp)'].apply(
            lambda x: f'Rp {x:,.0f}')
        st.dataframe(df_disp, use_container_width=True, hide_index=True, height=500)

        st.markdown('### Download Hasil')
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine='openpyxl') as writer:
            df_result[display_cols].to_excel(
                writer, sheet_name='Hasil Segmentasi', index=False)
            df_result.groupby('label_cluster').agg(
                Jumlah_Produk=('NAMA PRODUK', 'count'),
                Total_QTY    =('total_qty',   'sum'),
                Total_Nilai  =('total_nilai', 'sum')
            ).reindex(LABEL_ORDER).to_excel(writer, sheet_name='Ringkasan')

        st.download_button(
            label     = 'Download Excel Hasil Segmentasi',
            data      = buf.getvalue(),
            file_name = 'hasil_segmentasi_farmasi.xlsx',
            mime      = 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
        )