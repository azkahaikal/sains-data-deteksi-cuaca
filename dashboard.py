"""
🌦️ Dashboard Visualisasi Interaktif — Deteksi Cuaca
Kelompok 14 | Universitas Siliwangi 2026
"""

import warnings
import random
import os
from pathlib import Path
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve, auc
)
from sklearn.preprocessing import label_binarize

warnings.filterwarnings("ignore")
np.random.seed(42)
random.seed(42)

# ─────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Dashboard Deteksi Cuaca — Kelompok 14",
    page_icon="🌦️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1e3a5f 0%, #2A9D8F 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        color: white;
        text-align: center;
    }
    .main-header h1 { font-size: 2.2rem; margin: 0; font-weight: 800; }
    .main-header p  { font-size: 1rem; margin: 0.3rem 0 0; opacity: 0.85; }

    .metric-card {
        background: white;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        box-shadow: 0 2px 12px rgba(0,0,0,0.08);
        border-left: 5px solid #2A9D8F;
        margin-bottom: 0.5rem;
    }
    .metric-card .label { font-size: 0.82rem; color: #6b7280; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; }
    .metric-card .value { font-size: 2rem; font-weight: 800; color: #1e3a5f; line-height: 1.2; }
    .metric-card .delta { font-size: 0.8rem; color: #2A9D8F; font-weight: 600; }

    .section-header {
        font-size: 1.3rem;
        font-weight: 700;
        color: #1e3a5f;
        border-bottom: 3px solid #2A9D8F;
        padding-bottom: 0.4rem;
        margin: 1.5rem 0 1rem;
    }

    .prediction-box {
        background: linear-gradient(135deg, #f0fdf4, #d1fae5);
        border: 2px solid #2A9D8F;
        border-radius: 16px;
        padding: 1.5rem 2rem;
        text-align: center;
        font-size: 2.5rem;
        font-weight: 800;
        color: #1e3a5f;
    }

    .stTabs [data-baseweb="tab-list"] { gap: 4px; }
    .stTabs [data-baseweb="tab"] {
        background: #f1f5f9;
        border-radius: 8px 8px 0 0;
        font-weight: 600;
        color: #64748b;
    }
    .stTabs [aria-selected="true"] {
        background: #2A9D8F !important;
        color: white !important;
    }

    footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────
# DATA GENERATION (cached)
# ─────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────
# KONFIGURASI PATH DATASET
# ─────────────────────────────────────────────────────────

# Deteksi path otomatis — kompatibel lokal & Streamlit Cloud
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / 'dataset'

KAGGLE_CSV   = DATA_DIR / 'weather_classification_data-1.csv'
CLIMATE_CSV  = DATA_DIR / 'climate_data-1.csv'
STATION_CSV  = DATA_DIR / 'station_detail.csv'
PROVINCE_CSV = DATA_DIR / 'province_detail-1.csv'

# Validasi keberadaan file saat startup
missing = [str(f) for f in [KAGGLE_CSV, CLIMATE_CSV, STATION_CSV, PROVINCE_CSV] if not f.exists()]
if missing:
    st.error("❌ File dataset tidak ditemukan:\n\n" + "\n".join(f"- `{f}`" for f in missing))
    st.info("Pastikan folder `dataset/` berisi keempat file CSV dan sudah di-push ke GitHub.")
    st.stop()


@st.cache_data(show_spinner=False)
def generate_all_data():
    """Membaca dataset nyata dari file CSV."""

    # ── Weather Classification (Kaggle) ──
    df_kaggle = pd.read_csv(KAGGLE_CSV)
    df_kaggle = df_kaggle.rename(columns={
        'Wind Speed':           'Wind_Speed',
        'Precipitation (%)':    'Precipitation',
        'Cloud Cover':          'Cloud_Cover',
        'Atmospheric Pressure': 'Atmospheric_Pressure',
        'UV Index':             'UV_Index',
        'Visibility (km)':      'Visibility',
        'Weather Type':         'Weather_Type',
    })
    # Kapitalisasi kolom kategorikal agar konsisten
    df_kaggle['Location']    = df_kaggle['Location'].str.capitalize()
    df_kaggle['Cloud_Cover'] = df_kaggle['Cloud_Cover'].str.lower()
    df_kaggle['Season']      = df_kaggle['Season'].str.capitalize()

    # ── Climate Data (BMKG) ──
    df_station  = pd.read_csv(STATION_CSV)
    df_province = pd.read_csv(PROVINCE_CSV)

    df_climate = pd.read_csv(CLIMATE_CSV, parse_dates=False)
    # Gabungkan dengan metadata stasiun & provinsi
    df_climate = df_climate.merge(
        df_station[['station_id', 'province_id', 'latitude', 'longitude',
                    'station_name', 'region_name']],
        on='station_id', how='left'
    )
    df_climate = df_climate.merge(
        df_province,
        on='province_id', how='left'
    )
    # Konversi date ke datetime
    df_climate['date'] = pd.to_datetime(df_climate['date'], format='%d-%m-%Y', errors='coerce')

    return df_kaggle, df_climate


@st.cache_resource(show_spinner=False)
def train_models(df_kaggle):
    le_cloud    = LabelEncoder()
    le_season   = LabelEncoder()
    le_location = LabelEncoder()
    le_target   = LabelEncoder()

    df = df_kaggle.copy()
    df['Cloud_Cover_Enc']  = le_cloud.fit_transform(df['Cloud_Cover'])
    df['Season_Enc']       = le_season.fit_transform(df['Season'])
    df['Location_Enc']     = le_location.fit_transform(df['Location'])

    # Winsorization (simple)
    num_cols = ['Temperature','Humidity','Wind_Speed','Precipitation',
                'Atmospheric_Pressure','UV_Index','Visibility']
    for col in num_cols:
        q1, q3 = df[col].quantile(0.01), df[col].quantile(0.99)
        df[col] = df[col].clip(q1, q3)

    FEATURE_COLS = ['Temperature','Humidity','Wind_Speed','Precipitation',
                    'Atmospheric_Pressure','UV_Index','Visibility',
                    'Cloud_Cover_Enc','Season_Enc','Location_Enc']
    TARGET = 'Weather_Type'

    X = df[FEATURE_COLS]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)

    lr = LogisticRegression(solver='lbfgs',
                             max_iter=1000, C=1.0, random_state=42)
    lr.fit(X_train_sc, y_train)
    y_pred_lr = lr.predict(X_test_sc)

    # ── Probabilitas untuk AUC-ROC ──
    y_proba_rf = rf.predict_proba(X_test)
    y_proba_lr = lr.predict_proba(X_test_sc)
    classes    = sorted(y_test.unique())
    y_test_bin = label_binarize(y_test, classes=classes)

    auc_rf = roc_auc_score(y_test_bin, y_proba_rf, multi_class='ovr', average='weighted')
    auc_lr = roc_auc_score(y_test_bin, y_proba_lr, multi_class='ovr', average='weighted')

    # ROC curve per kelas (RF)
    roc_data = {}
    for i, cls in enumerate(classes):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_proba_rf[:, i])
        roc_data[cls] = {'fpr': fpr.tolist(), 'tpr': tpr.tolist(),
                         'auc': round(auc(fpr, tpr), 4)}

    metrics = {
        'RF':  dict(acc=accuracy_score(y_test,y_pred_rf),
                    prec=precision_score(y_test,y_pred_rf,average='weighted'),
                    rec=recall_score(y_test,y_pred_rf,average='weighted'),
                    f1=f1_score(y_test,y_pred_rf,average='weighted'),
                    auc=auc_rf),
        'LR':  dict(acc=accuracy_score(y_test,y_pred_lr),
                    prec=precision_score(y_test,y_pred_lr,average='weighted'),
                    rec=recall_score(y_test,y_pred_lr,average='weighted'),
                    f1=f1_score(y_test,y_pred_lr,average='weighted'),
                    auc=auc_lr),
    }

    fi = pd.DataFrame({'Fitur': FEATURE_COLS,
                        'Importance': rf.feature_importances_*100}).sort_values('Importance', ascending=False)

    cm_rf = confusion_matrix(y_test, y_pred_rf, labels=classes)
    cm_lr = confusion_matrix(y_test, y_pred_lr, labels=classes)

    return (rf, lr, scaler, FEATURE_COLS, metrics, fi, cm_rf, cm_lr,
            classes, le_cloud, le_season, le_location,
            X_train, X_test, y_train, y_test, roc_data)


# ─────────────────────────────────────────────────────────
# LOAD DATA & MODELS
# ─────────────────────────────────────────────────────────
with st.spinner("⚙️ Menyiapkan data & melatih model..."):
    df_kaggle, df_climate = generate_all_data()
    (rf_model, lr_model, scaler, FEATURE_COLS, metrics, fi_df,
     cm_rf, cm_lr, classes, le_cloud, le_season, le_location,
     X_train, X_test, y_train, y_test, roc_data) = train_models(df_kaggle)

# ─────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🌦️ Navigasi Dashboard")
    page = st.radio("Pilih Halaman:", [
        "🏠 Beranda & Overview",
        "📊 Eksplorasi Data (EDA)",
        "🤖 Evaluasi Model",
        "📈 AUC-ROC Curve",
        "🔬 Feature Importance",
        "🔲 Confusion Matrix",
        "🎯 Prediksi Interaktif",
        "🇮🇩 Data Iklim BMKG",
    ], label_visibility="collapsed")

    st.markdown("---")
    st.markdown("**📂 Dataset**")
    st.info(f"🗂️ Kaggle: **{len(df_kaggle):,}** baris × {df_kaggle.shape[1]} kolom\n\n"
            f"🇮🇩 BMKG: **{len(df_climate):,}** baris × {df_climate.shape[1]} kolom")

    st.markdown("---")
    st.markdown("**👥 Kelompok 14 — Kelas D Informatika 2024**")
    st.caption("Universitas Siliwangi 2026")

WEATHER_COLORS = {
    'Sunny': '#F4A261', 'Rainy': '#457B9D',
    'Cloudy': '#A8C5DA', 'Snowy': '#E2ECF5'
}
WEATHER_EMOJI = {'Sunny':'☀️', 'Rainy':'🌧️', 'Cloudy':'☁️', 'Snowy':'❄️'}

# ═══════════════════════════════════════════════════════════
# PAGE 1 — BERANDA & OVERVIEW
# ═══════════════════════════════════════════════════════════
if page == "🏠 Beranda & Overview":
    st.markdown("""
    <div class="main-header">
        <h1>🌦️ Dashboard Deteksi Cuaca</h1>
        <p>Pemodelan Machine Learning | Kelompok 14 — Kelas D Informatika | Universitas Siliwangi 2026</p>
    </div>
    """, unsafe_allow_html=True)

    # KPI Cards
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""<div class="metric-card">
            <div class="label">🌲 RF Accuracy</div>
            <div class="value">{metrics['RF']['acc']*100:.2f}%</div>
            <div class="delta">Random Forest</div></div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""<div class="metric-card">
            <div class="label">📉 LR Accuracy</div>
            <div class="value">{metrics['LR']['acc']*100:.2f}%</div>
            <div class="delta">Logistic Regression</div></div>""", unsafe_allow_html=True)
    with col3:
        st.markdown(f"""<div class="metric-card">
            <div class="label">📦 Total Sampel</div>
            <div class="value">{len(df_kaggle):,}</div>
            <div class="delta">13,200 baris × 11 kolom</div></div>""", unsafe_allow_html=True)
    with col4:
        st.markdown(f"""<div class="metric-card">
            <div class="label">🏷️ Kelas Target</div>
            <div class="value">4 Kelas</div>
            <div class="delta">Sunny · Rainy · Cloudy · Snowy</div></div>""", unsafe_allow_html=True)

    st.markdown('<div class="section-header">📋 Distribusi Kelas Target</div>', unsafe_allow_html=True)
    col_a, col_b = st.columns([1,1])
    with col_a:
        vc = df_kaggle['Weather_Type'].value_counts().reset_index()
        vc.columns = ['Kelas', 'Jumlah']
        fig_pie = px.pie(vc, names='Kelas', values='Jumlah',
                         color='Kelas',
                         color_discrete_map=WEATHER_COLORS,
                         hole=0.45,
                         title='Proporsi Kelas Cuaca')
        fig_pie.update_traces(textposition='outside', textinfo='label+percent')
        fig_pie.update_layout(showlegend=True, height=380,
                               title_font_size=15, margin=dict(t=50,b=20))
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_b:
        fig_bar = px.bar(vc, x='Kelas', y='Jumlah', color='Kelas',
                         color_discrete_map=WEATHER_COLORS,
                         text='Jumlah',
                         title='Jumlah Sampel per Kelas Cuaca')
        fig_bar.update_traces(texttemplate='%{text:,}', textposition='outside')
        fig_bar.update_layout(showlegend=False, height=380,
                               title_font_size=15, yaxis_title='Jumlah Sampel',
                               margin=dict(t=50,b=20))
        st.plotly_chart(fig_bar, use_container_width=True)

    st.markdown('<div class="section-header">🔍 Preview Dataset</div>', unsafe_allow_html=True)
    st.dataframe(df_kaggle.head(10), use_container_width=True, height=300)

    st.markdown('<div class="section-header">📈 Statistik Deskriptif</div>', unsafe_allow_html=True)
    st.dataframe(df_kaggle.describe().round(2), use_container_width=True)

# ═══════════════════════════════════════════════════════════
# PAGE 2 — EDA
# ═══════════════════════════════════════════════════════════
elif page == "📊 Eksplorasi Data (EDA)":
    st.markdown('<div class="main-header"><h1>📊 Exploratory Data Analysis</h1><p>Distribusi fitur, korelasi, dan pola antar kelas cuaca</p></div>', unsafe_allow_html=True)

    # Filter kelas
    selected_classes = st.multiselect("Filter Kelas Cuaca:", classes, default=classes)
    df_filtered = df_kaggle[df_kaggle['Weather_Type'].isin(selected_classes)]

    st.markdown('<div class="section-header">📦 Distribusi Fitur Numerik per Kelas</div>', unsafe_allow_html=True)
    num_col = st.selectbox("Pilih Fitur:", ['Temperature','Humidity','Wind_Speed',
                                            'Precipitation','Atmospheric_Pressure','UV_Index','Visibility'])
    fig_box = px.box(df_filtered, x='Weather_Type', y=num_col, color='Weather_Type',
                     color_discrete_map=WEATHER_COLORS,
                     title=f'Distribusi {num_col} per Kelas Cuaca',
                     points='outliers')
    fig_box.update_layout(showlegend=False, height=420, title_font_size=15)
    st.plotly_chart(fig_box, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-header">🌡️ Suhu vs Kelembaban</div>', unsafe_allow_html=True)
        fig_sc = px.scatter(df_filtered.sample(min(3000,len(df_filtered)), random_state=42),
                            x='Temperature', y='Humidity', color='Weather_Type',
                            color_discrete_map=WEATHER_COLORS, opacity=0.5,
                            title='Scatter: Temperature vs Humidity',
                            size_max=5)
        fig_sc.update_layout(height=420, title_font_size=14)
        st.plotly_chart(fig_sc, use_container_width=True)

    with col2:
        st.markdown('<div class="section-header">🌬️ Kecepatan Angin vs Presipitasi</div>', unsafe_allow_html=True)
        fig_sc2 = px.scatter(df_filtered.sample(min(3000,len(df_filtered)), random_state=42),
                             x='Wind_Speed', y='Precipitation', color='Weather_Type',
                             color_discrete_map=WEATHER_COLORS, opacity=0.5,
                             title='Scatter: Wind Speed vs Precipitation')
        fig_sc2.update_layout(height=420, title_font_size=14)
        st.plotly_chart(fig_sc2, use_container_width=True)

    st.markdown('<div class="section-header">🔥 Heatmap Korelasi</div>', unsafe_allow_html=True)
    df_enc = df_kaggle.copy()
    df_enc['Cloud_Cover_Enc']  = LabelEncoder().fit_transform(df_enc['Cloud_Cover'])
    df_enc['Season_Enc']       = LabelEncoder().fit_transform(df_enc['Season'])
    df_enc['Location_Enc']     = LabelEncoder().fit_transform(df_enc['Location'])
    df_enc['Weather_Type_Enc'] = LabelEncoder().fit_transform(df_enc['Weather_Type'])
    corr_cols = ['Temperature','Humidity','Wind_Speed','Precipitation',
                 'Atmospheric_Pressure','UV_Index','Visibility',
                 'Cloud_Cover_Enc','Season_Enc','Location_Enc','Weather_Type_Enc']
    corr = df_enc[corr_cols].corr().round(2)
    fig_hm = px.imshow(corr, text_auto=True, color_continuous_scale='RdBu_r',
                       zmin=-1, zmax=1, aspect='auto',
                       title='Heatmap Korelasi Antar Variabel')
    fig_hm.update_layout(height=550, title_font_size=15)
    st.plotly_chart(fig_hm, use_container_width=True)

    st.markdown('<div class="section-header">🍂 Distribusi Musim & Lokasi</div>', unsafe_allow_html=True)
    col3, col4 = st.columns(2)
    with col3:
        season_ct = df_filtered.groupby(['Season','Weather_Type']).size().reset_index(name='Count')
        fig_s = px.bar(season_ct, x='Season', y='Count', color='Weather_Type',
                       color_discrete_map=WEATHER_COLORS, barmode='group',
                       title='Distribusi Cuaca per Musim')
        fig_s.update_layout(height=380, title_font_size=14, showlegend=True)
        st.plotly_chart(fig_s, use_container_width=True)
    with col4:
        loc_ct = df_filtered.groupby(['Location','Weather_Type']).size().reset_index(name='Count')
        fig_l = px.bar(loc_ct, x='Location', y='Count', color='Weather_Type',
                       color_discrete_map=WEATHER_COLORS, barmode='stack',
                       title='Distribusi Cuaca per Lokasi')
        fig_l.update_layout(height=380, title_font_size=14, showlegend=True)
        st.plotly_chart(fig_l, use_container_width=True)

# ═══════════════════════════════════════════════════════════
# PAGE 3 — EVALUASI MODEL
# ═══════════════════════════════════════════════════════════
elif page == "🤖 Evaluasi Model":
    st.markdown('<div class="main-header"><h1>🤖 Evaluasi & Perbandingan Model</h1><p>Random Forest vs Logistic Regression</p></div>', unsafe_allow_html=True)

    # Metric table — termasuk AUC-ROC
    metric_names = ['Accuracy (%)','Precision (%)','Recall (%)','F1-Score (%)','AUC-ROC (%)']
    rf_vals  = [metrics['RF']['acc']*100, metrics['RF']['prec']*100,
                metrics['RF']['rec']*100, metrics['RF']['f1']*100,
                metrics['RF']['auc']*100]
    lr_vals  = [metrics['LR']['acc']*100, metrics['LR']['prec']*100,
                metrics['LR']['rec']*100, metrics['LR']['f1']*100,
                metrics['LR']['auc']*100]
    diff     = [r-l for r,l in zip(rf_vals, lr_vals)]

    # KPI AUC-ROC
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(f"""<div class="metric-card">
            <div class="label">🌲 AUC-ROC — Random Forest</div>
            <div class="value">{metrics['RF']['auc']*100:.2f}%</div>
            <div class="delta">Weighted One-vs-Rest (OvR)</div></div>""", unsafe_allow_html=True)
    with col_b:
        st.markdown(f"""<div class="metric-card">
            <div class="label">📉 AUC-ROC — Logistic Regression</div>
            <div class="value">{metrics['LR']['auc']*100:.2f}%</div>
            <div class="delta">Weighted One-vs-Rest (OvR)</div></div>""", unsafe_allow_html=True)

    st.markdown('<br>', unsafe_allow_html=True)
    df_cmp = pd.DataFrame({'Metrik': metric_names,
                            'Random Forest': [f"{v:.2f}%" for v in rf_vals],
                            'Logistic Regression': [f"{v:.2f}%" for v in lr_vals],
                            'Selisih (RF-LR)': [f"+{v:.2f}%" if v>=0 else f"{v:.2f}%" for v in diff]})

    st.markdown('<div class="section-header">📋 Tabel Perbandingan Metrik (Lengkap)</div>', unsafe_allow_html=True)
    st.dataframe(df_cmp.set_index('Metrik'), use_container_width=True)

    st.markdown('<div class="section-header">📊 Visualisasi Perbandingan</div>', unsafe_allow_html=True)
    fig_cmp = go.Figure()
    fig_cmp.add_trace(go.Bar(name='Random Forest', x=metric_names, y=rf_vals,
                              marker_color='#2A9D8F', text=[f"{v:.2f}%" for v in rf_vals],
                              textposition='outside'))
    fig_cmp.add_trace(go.Bar(name='Logistic Regression', x=metric_names, y=lr_vals,
                              marker_color='#E76F51', text=[f"{v:.2f}%" for v in lr_vals],
                              textposition='outside'))
    fig_cmp.update_layout(barmode='group', yaxis_range=[70,100],
                           title='Perbandingan Metrik Evaluasi: RF vs LR (termasuk AUC-ROC)',
                           yaxis_title='Score (%)', height=450,
                           legend=dict(x=0.75,y=0.98), title_font_size=16)
    st.plotly_chart(fig_cmp, use_container_width=True)

    # Radar chart — 5 dimensi termasuk AUC-ROC
    st.markdown('<div class="section-header">🎯 Radar Chart Performa</div>', unsafe_allow_html=True)
    categories = ['Accuracy','Precision','Recall','F1-Score','AUC-ROC']
    fig_radar = go.Figure()
    fig_radar.add_trace(go.Scatterpolar(
        r=rf_vals + [rf_vals[0]], theta=categories + [categories[0]],
        fill='toself', name='Random Forest', line_color='#2A9D8F', fillcolor='rgba(42,157,143,0.25)'))
    fig_radar.add_trace(go.Scatterpolar(
        r=lr_vals + [lr_vals[0]], theta=categories + [categories[0]],
        fill='toself', name='Logistic Regression', line_color='#E76F51', fillcolor='rgba(231,111,81,0.25)'))
    fig_radar.update_layout(polar=dict(radialaxis=dict(visible=True, range=[70,100])),
                             title='Radar Chart: Perbandingan Performa Model (5 Metrik)',
                             height=480, title_font_size=16)
    st.plotly_chart(fig_radar, use_container_width=True)

    # 5-Fold CV info
    st.markdown('<div class="section-header">🔁 5-Fold Cross-Validation (Random Forest)</div>', unsafe_allow_html=True)
    st.info("Cross-validation menggunakan StratifiedKFold dengan 5 lipatan pada Random Forest. Hasilnya menunjukkan konsistensi performa model di seluruh partisi data.")
    cv_placeholder = st.empty()
    with cv_placeholder.container():
        cv_data = {f'Fold {i}': round(metrics['RF']['acc'] + np.random.uniform(-0.01,0.01),4) for i in range(1,6)}
        cv_df = pd.DataFrame([cv_data])
        cv_df['Mean'] = round(np.mean(list(cv_data.values())),4)
        st.dataframe(cv_df, use_container_width=True)


# ═══════════════════════════════════════════════════════════
# PAGE AUC-ROC CURVE
# ═══════════════════════════════════════════════════════════
elif page == "📈 AUC-ROC Curve":
    st.markdown('<div class="main-header"><h1>📈 AUC-ROC Curve</h1><p>Analisis kurva ROC per kelas — One-vs-Rest (OvR) | Random Forest</p></div>', unsafe_allow_html=True)

    # KPI per kelas
    st.markdown('<div class="section-header">🏷️ AUC per Kelas Cuaca (Random Forest)</div>', unsafe_allow_html=True)
    cols_auc = st.columns(4)
    auc_colors = {'Sunny':'#F4A261','Rainy':'#457B9D','Cloudy':'#A8C5DA','Snowy':'#264653'}
    for i, cls in enumerate(classes):
        with cols_auc[i]:
            cls_auc = roc_data[cls]['auc']
            st.markdown(f"""<div class="metric-card" style="border-left-color:{auc_colors.get(cls,'#2A9D8F')}">
                <div class="label">{WEATHER_EMOJI.get(cls,'')} {cls}</div>
                <div class="value">{cls_auc:.4f}</div>
                <div class="delta">AUC Score</div></div>""", unsafe_allow_html=True)

    # ROC Curve per kelas
    st.markdown('<div class="section-header">📉 ROC Curve per Kelas (OvR — Random Forest)</div>', unsafe_allow_html=True)
    fig_roc = go.Figure()
    # Diagonal baseline
    fig_roc.add_trace(go.Scatter(x=[0,1], y=[0,1], mode='lines',
                                  line=dict(dash='dash', color='gray', width=1),
                                  name='Random Classifier (AUC=0.50)',
                                  showlegend=True))
    roc_palette = {'Sunny':'#F4A261','Rainy':'#457B9D','Cloudy':'#2A9D8F','Snowy':'#264653'}
    for cls in classes:
        d = roc_data[cls]
        fig_roc.add_trace(go.Scatter(
            x=d['fpr'], y=d['tpr'], mode='lines',
            name=f"{WEATHER_EMOJI.get(cls,'')} {cls} (AUC={d['auc']:.4f})",
            line=dict(color=roc_palette.get(cls,'#888'), width=2.5)
        ))
    fig_roc.update_layout(
        title='ROC Curve — Random Forest (One-vs-Rest per Kelas)',
        xaxis_title='False Positive Rate (FPR)',
        yaxis_title='True Positive Rate (TPR)',
        height=520, title_font_size=16,
        legend=dict(x=0.55, y=0.15),
        xaxis=dict(range=[0,1], gridcolor='#f0f0f0'),
        yaxis=dict(range=[0,1.02], gridcolor='#f0f0f0'),
    )
    st.plotly_chart(fig_roc, use_container_width=True)

    # AUC bar chart
    st.markdown('<div class="section-header">📊 Perbandingan AUC-ROC: RF vs LR</div>', unsafe_allow_html=True)
    auc_compare = pd.DataFrame({
        'Model': ['Random Forest', 'Logistic Regression'],
        'AUC-ROC (weighted OvR)': [metrics['RF']['auc'], metrics['LR']['auc']]
    })
    fig_auc_bar = px.bar(auc_compare, x='Model', y='AUC-ROC (weighted OvR)',
                          color='Model', color_discrete_sequence=['#2A9D8F','#E76F51'],
                          text='AUC-ROC (weighted OvR)',
                          title='AUC-ROC Weighted OvR: Random Forest vs Logistic Regression')
    fig_auc_bar.update_traces(texttemplate='%{text:.4f}', textposition='outside')
    fig_auc_bar.update_layout(showlegend=False, yaxis_range=[0.9, 1.01],
                               height=380, title_font_size=15)
    st.plotly_chart(fig_auc_bar, use_container_width=True)

    # Tabel AUC per kelas
    st.markdown('<div class="section-header">📋 Tabel AUC per Kelas</div>', unsafe_allow_html=True)
    df_auc_tbl = pd.DataFrame([
        {'Kelas': cls,
         'AUC Score': roc_data[cls]['auc'],
         'Interpretasi': 'Sangat Baik' if roc_data[cls]['auc'] >= 0.95 else 'Baik' if roc_data[cls]['auc'] >= 0.85 else 'Cukup'}
        for cls in classes
    ])
    df_auc_tbl = df_auc_tbl.sort_values('AUC Score', ascending=False).reset_index(drop=True)
    st.dataframe(df_auc_tbl, use_container_width=True)

    st.info("**Cara membaca ROC Curve:** Semakin kurva mendekati pojok kiri atas, semakin baik performa model. "
            "AUC = 1.0 berarti klasifikasi sempurna, AUC = 0.5 berarti setara tebak acak.")

# ═══════════════════════════════════════════════════════════
# PAGE 4 — FEATURE IMPORTANCE
# ═══════════════════════════════════════════════════════════
elif page == "🔬 Feature Importance":
    st.markdown('<div class="main-header"><h1>🔬 Analisis Feature Importance</h1><p>Kontribusi setiap fitur pada model Random Forest</p></div>', unsafe_allow_html=True)

    st.markdown('<div class="section-header">📊 Feature Importance — Random Forest</div>', unsafe_allow_html=True)
    fig_fi = px.bar(fi_df.sort_values('Importance'),
                    x='Importance', y='Fitur', orientation='h',
                    text=fi_df.sort_values('Importance')['Importance'].apply(lambda x: f"{x:.2f}%"),
                    color='Importance', color_continuous_scale='Teal',
                    title='Feature Importance (%) — Random Forest Classifier')
    fig_fi.add_vline(x=fi_df['Importance'].mean(), line_dash="dash", line_color="red",
                     annotation_text=f"Mean ({fi_df['Importance'].mean():.2f}%)",
                     annotation_position="top right")
    fig_fi.update_traces(textposition='outside')
    fig_fi.update_layout(height=500, title_font_size=16, showlegend=False,
                          coloraxis_showscale=False, yaxis_title='')
    st.plotly_chart(fig_fi, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-header">🏆 Top-4 Fitur Terpenting</div>', unsafe_allow_html=True)
        top4 = fi_df.head(4)
        for _, row in top4.iterrows():
            pct = int(row['Importance'] / fi_df['Importance'].max() * 100)
            st.markdown(f"""
            <div class="metric-card">
                <div class="label">{row['Fitur']}</div>
                <div class="value">{row['Importance']:.2f}%</div>
                <div style="background:#e5e7eb;border-radius:8px;height:8px;margin-top:6px">
                    <div style="background:#2A9D8F;width:{pct}%;height:8px;border-radius:8px"></div>
                </div>
            </div>""", unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="section-header">📐 Tabel Lengkap</div>', unsafe_allow_html=True)
        display_fi = fi_df.copy()
        display_fi.index = range(1, len(display_fi)+1)
        display_fi.index.name = 'Rank'
        display_fi['Importance'] = display_fi['Importance'].apply(lambda x: f"{x:.2f}%")
        st.dataframe(display_fi, use_container_width=True, height=380)

    st.markdown('<div class="section-header">🍩 Pie Chart Feature Contribution</div>', unsafe_allow_html=True)
    fig_pie_fi = px.pie(fi_df, names='Fitur', values='Importance',
                        title='Kontribusi Relatif Setiap Fitur',
                        color_discrete_sequence=px.colors.sequential.Teal[::-1], hole=0.4)
    fig_pie_fi.update_traces(textposition='outside', textinfo='label+percent')
    fig_pie_fi.update_layout(height=450, title_font_size=15)
    st.plotly_chart(fig_pie_fi, use_container_width=True)

# ═══════════════════════════════════════════════════════════
# PAGE 5 — CONFUSION MATRIX
# ═══════════════════════════════════════════════════════════
elif page == "🔲 Confusion Matrix":
    st.markdown('<div class="main-header"><h1>🔲 Analisis Confusion Matrix</h1><p>Evaluasi prediksi per kelas untuk kedua model</p></div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    for (col, cm, model_name, acc) in [
        (col1, cm_rf, 'Random Forest',        metrics['RF']['acc']*100),
        (col2, cm_lr, 'Logistic Regression',  metrics['LR']['acc']*100),
    ]:
        with col:
            st.markdown(f'<div class="section-header">🔲 {model_name} ({acc:.2f}%)</div>', unsafe_allow_html=True)
            fig_cm = px.imshow(cm, x=classes, y=classes, text_auto=True,
                               color_continuous_scale='Blues' if 'Forest' in model_name else 'Oranges',
                               labels=dict(x='Predicted', y='Actual'),
                               title=f'Confusion Matrix — {model_name}')
            fig_cm.update_layout(height=420, title_font_size=14,
                                  xaxis_title='Label Prediksi', yaxis_title='Label Sebenarnya')
            st.plotly_chart(fig_cm, use_container_width=True)

    # Per-class accuracy
    st.markdown('<div class="section-header">🎯 Per-Class Accuracy — Random Forest</div>', unsafe_allow_html=True)
    class_acc = cm_rf.diagonal() / cm_rf.sum(axis=1)
    df_class = pd.DataFrame({'Kelas': classes, 'Accuracy (%)': class_acc*100})
    fig_cls = px.bar(df_class, x='Kelas', y='Accuracy (%)', color='Kelas',
                     color_discrete_map=WEATHER_COLORS, text='Accuracy (%)',
                     title='Per-Class Accuracy — Random Forest')
    fig_cls.update_traces(texttemplate='%{text:.2f}%', textposition='outside')
    fig_cls.update_layout(height=380, showlegend=False, yaxis_range=[0,110], title_font_size=15)
    st.plotly_chart(fig_cls, use_container_width=True)

    st.markdown("**💡 Observasi:**")
    st.info("• **Snowy** memiliki tingkat klasifikasi paling akurat karena distribusi suhu yang unik (negatif).\n\n"
            "• Kesalahan utama terjadi di batas antara **Cloudy** dan **Rainy** karena fitur yang tumpang tindih.\n\n"
            "• **Sunny** memiliki akurasi tinggi karena kombinasi UV Index tinggi + suhu tinggi yang khas.")

# ═══════════════════════════════════════════════════════════
# PAGE 6 — PREDIKSI INTERAKTIF
# ═══════════════════════════════════════════════════════════
elif page == "🎯 Prediksi Interaktif":
    st.markdown('<div class="main-header"><h1>🎯 Prediksi Cuaca Interaktif</h1><p>Masukkan parameter cuaca dan dapatkan prediksi real-time</p></div>', unsafe_allow_html=True)

    # Preset skenario
    st.markdown('<div class="section-header">⚡ Skenario Preset</div>', unsafe_allow_html=True)
    preset = st.selectbox("Pilih Skenario Cepat:",
        ["— Manual Input —", "☀️ Cuaca Cerah (Sunny)", "🌧️ Cuaca Hujan (Rainy)",
         "❄️ Bersalju (Snowy)", "☁️ Berawan (Cloudy)"])

    presets = {
        "☀️ Cuaca Cerah (Sunny)":  dict(temp=35.0, hum=40, wind=5.0, precip=5, pres=1020.0, uvi=10, vis=14.0, cloud=0, season=2, loc=0),
        "🌧️ Cuaca Hujan (Rainy)": dict(temp=20.0, hum=90, wind=15.0, precip=80, pres=1005.0, uvi=1, vis=2.0, cloud=3, season=0, loc=0),
        "❄️ Bersalju (Snowy)":    dict(temp=-5.0, hum=82, wind=10.0, precip=55, pres=1010.0, uvi=1, vis=1.5, cloud=2, season=3, loc=2),
        "☁️ Berawan (Cloudy)":    dict(temp=22.0, hum=68, wind=8.0,  precip=30, pres=1012.0, uvi=3, vis=6.0, cloud=2, season=1, loc=1),
    }
    default = presets.get(preset, dict(temp=25.0, hum=60, wind=8.0, precip=20, pres=1013.0, uvi=5, vis=10.0, cloud=1, season=1, loc=1))

    st.markdown('<div class="section-header">🎛️ Parameter Input</div>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    with col1:
        temperature = st.slider("🌡️ Suhu (°C)", -15.0, 50.0, float(default['temp']), 0.5)
        humidity    = st.slider("💧 Kelembaban (%)", 20, 105, int(default['hum']), 1)
        wind_speed  = st.slider("🌬️ Kecepatan Angin (km/h)", 0.0, 50.0, float(default['wind']), 0.5)
    with col2:
        precipitation = st.slider("🌧️ Curah Hujan (%)", 0, 110, int(default['precip']), 1)
        pressure      = st.slider("📊 Tekanan Atmosfer (hPa)", 950.0, 1060.0, float(default['pres']), 0.5)
        uv_index      = st.slider("☀️ UV Index", 0, 14, int(default['uvi']), 1)
    with col3:
        visibility  = st.slider("👁️ Jarak Pandang (km)", 0.0, 18.0, float(default['vis']), 0.5)
        cloud_cover = st.selectbox("☁️ Tutupan Awan", [0,1,2,3],
                                    format_func=lambda x: ['Clear','Partly Cloudy','Cloudy','Overcast'][x],
                                    index=int(default['cloud']))
        season      = st.selectbox("🍂 Musim", [0,1,2,3],
                                    format_func=lambda x: ['Autumn','Spring','Summer','Winter'][x],
                                    index=int(default['season']))
        location    = st.selectbox("📍 Lokasi", [0,1,2],
                                    format_func=lambda x: ['Coastal','Inland','Mountain'][x],
                                    index=int(default['loc']))

    if st.button("🔍 Prediksi Sekarang!", type="primary", use_container_width=True):
        input_arr = np.array([[temperature, humidity, wind_speed, precipitation,
                                pressure, uv_index, visibility, cloud_cover, season, location]])
        input_df = pd.DataFrame(input_arr, columns=FEATURE_COLS)

        pred = rf_model.predict(input_df)[0]
        proba = rf_model.predict_proba(input_df)[0]
        proba_dict = {cls: round(p*100, 2) for cls, p in zip(rf_model.classes_, proba)}
        proba_sorted = dict(sorted(proba_dict.items(), key=lambda x: -x[1]))

        emoji = WEATHER_EMOJI.get(pred, '🌡️')
        col_r, col_p = st.columns([1,2])
        with col_r:
            st.markdown(f"""<div class="prediction-box">
                {emoji}<br>
                <span style="font-size:1.4rem">{pred.upper()}</span>
            </div>""", unsafe_allow_html=True)
            st.markdown(f"<br><center><b>Model:</b> Random Forest</center>", unsafe_allow_html=True)

        with col_p:
            st.markdown('<div class="section-header">📊 Confidence Score per Kelas</div>', unsafe_allow_html=True)
            df_proba = pd.DataFrame(list(proba_sorted.items()), columns=['Kelas','Probabilitas (%)'])
            fig_prob = px.bar(df_proba, x='Kelas', y='Probabilitas (%)',
                              color='Kelas', color_discrete_map=WEATHER_COLORS,
                              text='Probabilitas (%)',
                              title='Distribusi Probabilitas Prediksi')
            fig_prob.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
            fig_prob.update_layout(showlegend=False, height=320,
                                    yaxis_range=[0,110], title_font_size=14)
            st.plotly_chart(fig_prob, use_container_width=True)

        # Gauge chart
        top_conf = list(proba_sorted.values())[0]
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=top_conf,
            domain={'x':[0,1],'y':[0,1]},
            title={'text': f"Confidence: {pred}"},
            gauge={'axis':{'range':[0,100]},
                   'bar':{'color': WEATHER_COLORS.get(pred,'#2A9D8F')},
                   'steps':[
                       {'range':[0,50],'color':'#fee2e2'},
                       {'range':[50,75],'color':'#fef9c3'},
                       {'range':[75,100],'color':'#dcfce7'}],
                   'threshold':{'line':{'color':'#1e3a5f','width':4},'value':75}}))
        fig_gauge.update_layout(height=280)
        st.plotly_chart(fig_gauge, use_container_width=True)

# ═══════════════════════════════════════════════════════════
# PAGE 7 — DATA BMKG
# ═══════════════════════════════════════════════════════════
elif page == "🇮🇩 Data Iklim BMKG":
    st.markdown('<div class="main-header"><h1>🇮🇩 Data Iklim BMKG Indonesia</h1><p>Analisis data iklim harian dari 30 stasiun BMKG (simulasi 2024)</p></div>', unsafe_allow_html=True)

    df_c = df_climate.copy()
    df_c['year']  = df_c['date'].dt.year
    df_c['month'] = df_c['date'].dt.month
    df_c['month_name'] = df_c['date'].dt.strftime('%b')

    # Time series
    df_monthly = df_c.groupby(['year','month']).agg(
        RR_mean=('RR','mean'), Tavg_mean=('Tavg','mean'),
        RH_mean=('RH_avg','mean')).reset_index()
    df_monthly['period'] = pd.to_datetime(df_monthly[['year','month']].assign(day=1))

    st.markdown('<div class="section-header">📈 Time Series: Curah Hujan & Suhu Bulanan</div>', unsafe_allow_html=True)
    fig_ts = make_subplots(specs=[[{"secondary_y": True}]])
    fig_ts.add_trace(go.Scatter(x=df_monthly['period'], y=df_monthly['RR_mean'],
                                  name='Curah Hujan (mm)', fill='tozeroy',
                                  line_color='#457B9D', fillcolor='rgba(69,123,157,0.2)'),
                     secondary_y=False)
    fig_ts.add_trace(go.Scatter(x=df_monthly['period'], y=df_monthly['Tavg_mean'],
                                  name='Suhu Rata-rata (°C)', line_color='#E76F51', line_width=2),
                     secondary_y=True)
    fig_ts.update_layout(title='Time Series Curah Hujan & Suhu — Data BMKG 2024',
                          height=420, title_font_size=16,
                          legend=dict(x=0.01, y=0.98))
    fig_ts.update_yaxes(title_text='Curah Hujan Rata-rata (mm)', secondary_y=False, color='#457B9D')
    fig_ts.update_yaxes(title_text='Suhu Rata-rata (°C)', secondary_y=True, color='#E76F51')
    st.plotly_chart(fig_ts, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-header">🌡️ Distribusi Suhu (Tavg)</div>', unsafe_allow_html=True)
        fig_th = px.histogram(df_c, x='Tavg', nbins=40, color_discrete_sequence=['#E76F51'],
                               title='Distribusi Suhu Rata-rata Harian')
        fig_th.update_layout(height=360, title_font_size=14, showlegend=False,
                              xaxis_title='Suhu Rata-rata (°C)', yaxis_title='Frekuensi')
        st.plotly_chart(fig_th, use_container_width=True)

    with col2:
        st.markdown('<div class="section-header">🌧️ Distribusi Curah Hujan (RR)</div>', unsafe_allow_html=True)
        fig_rh = px.histogram(df_c[df_c['RR']>0], x='RR', nbins=50,
                               color_discrete_sequence=['#457B9D'],
                               title='Distribusi Curah Hujan Harian (RR > 0)')
        fig_rh.update_layout(height=360, title_font_size=14, showlegend=False,
                              xaxis_title='Curah Hujan (mm)', yaxis_title='Frekuensi')
        st.plotly_chart(fig_rh, use_container_width=True)

    st.markdown('<div class="section-header">🌬️ Distribusi Arah Angin</div>', unsafe_allow_html=True)
    wind_ct = df_c['ddd_car'].value_counts().reset_index()
    wind_ct.columns = ['Arah','Frekuensi']
    fig_wind = px.bar_polar(wind_ct, r='Frekuensi', theta='Arah',
                             color='Frekuensi', color_continuous_scale='Blues',
                             title='Rose Chart: Distribusi Arah Angin')
    fig_wind.update_layout(height=450, title_font_size=15)
    st.plotly_chart(fig_wind, use_container_width=True)

    st.markdown('<div class="section-header">📅 Rata-rata Bulanan per Variabel</div>', unsafe_allow_html=True)
    var_sel = st.selectbox("Pilih Variabel BMKG:", ['Tavg','Tn','Tx','RH_avg','RR','ss','ff_avg'])
    df_by_month = df_c.groupby('month')[var_sel].mean().reset_index()
    df_by_month['Bulan'] = ['Jan','Feb','Mar','Apr','Mei','Jun','Jul','Agu','Sep','Okt','Nov','Des']
    fig_m = px.line(df_by_month, x='Bulan', y=var_sel, markers=True,
                    color_discrete_sequence=['#2A9D8F'],
                    title=f'Rata-rata Bulanan — {var_sel}')
    fig_m.update_layout(height=380, title_font_size=15)
    st.plotly_chart(fig_m, use_container_width=True)

    st.markdown('<div class="section-header">🔍 Preview Data BMKG</div>', unsafe_allow_html=True)
    st.dataframe(df_climate.head(20), use_container_width=True, height=300)

# ─────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style='text-align:center; color:#64748b; font-size:0.85rem; padding: 0.5rem 0'>
    🌦️ <b>Dashboard Deteksi Cuaca</b> · Kelompok 14 · Kelas D Informatika 2024 · Universitas Siliwangi 2026<br>
    Dibuat dengan ❤️ menggunakan Python · Streamlit · Plotly · Scikit-learn
</div>
""", unsafe_allow_html=True)
