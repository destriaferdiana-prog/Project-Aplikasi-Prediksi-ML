import os
import sys
import subprocess
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

# Jalankan otomatis lewat Streamlit jika dipanggil dengan `python app.py`
if __name__ == "__main__":
    from streamlit.runtime.scriptrunner import get_script_run_ctx
    if get_script_run_ctx() is None:
        sys.exit(subprocess.call([sys.executable, "-m", "streamlit", "run", os.path.abspath(__file__)]))

# ==========================================================
# 1. KONFIGURASI HALAMAN & STYLE (CSS)
# ==========================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
st.set_page_config(page_title="Aplikasi Prediksi ML", layout="wide")

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background-color: #F4F7FB; color: #0F172A; }

/* Sidebar */
[data-testid="stSidebar"] { background-color: #FFFFFF; border-right: 1px solid #E2E8F0; }
.brand { padding: 14px 16px; background: #F1F5F9; border-left: 4px solid #2563EB; border-radius: 8px; margin-bottom: 18px; }
.brand-title { font-size: 16px; font-weight: 700; color: #1E3A8A; margin: 0; }
.brand-sub { font-size: 12px; color: #64748B; margin: 2px 0 0 0; }

/* Hero Banner */
.hero { background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 100%); color: #FFFFFF; padding: 26px 30px; border-radius: 16px; margin-bottom: 22px; box-shadow: 0 8px 24px rgba(37,99,235,0.16); }
.hero h1 { margin: 0; font-size: 26px; font-weight: 700; color: #FFFFFF; letter-spacing: -0.02em; }
.hero p { margin: 6px 0 14px 0; font-size: 14px; color: #DBEAFE; }
.tag { background: rgba(255,255,255,0.16); border: 1px solid rgba(255,255,255,0.22); color: #FFFFFF; padding: 4px 12px; border-radius: 999px; font-size: 11.5px; font-weight: 600; margin-right: 6px; display: inline-block; }

/* Kartu Ringkasan / KPI */
.kpi-card { background: #FFFFFF; border: 1px solid #E2E8F0; border-top: 3px solid #2563EB; border-radius: 12px; padding: 16px 20px; box-shadow: 0 2px 8px rgba(15,23,42,0.03); }
.kpi-label { font-size: 12px; font-weight: 600; color: #64748B; text-transform: uppercase; letter-spacing: 0.04em; margin: 0; }
.kpi-value { font-size: 24px; font-weight: 700; color: #0F172A; margin: 4px 0 2px 0; }
.kpi-note { font-size: 12.5px; color: #475569; margin: 0; }

/* Grid Metrik Performa (Anti Terpotong) */
.metric-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; margin: 8px 0 12px 0; }
.metric-item { background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 10px; padding: 11px 14px; }
.metric-item-label { font-size: 11.5px; font-weight: 600; color: #64748B; text-transform: uppercase; letter-spacing: 0.03em; margin: 0; }
.metric-item-val { font-size: 20px; font-weight: 700; color: #0F172A; margin: 3px 0 0 0; white-space: nowrap; }

/* Kartu Hasil Prediksi */
.res-box { background: #FFFFFF; border: 1px solid #BFDBFE; border-left: 6px solid #2563EB; border-radius: 12px; padding: 18px 22px; margin: 10px 0 14px 0; box-shadow: 0 4px 12px rgba(37,99,235,0.08); }
.res-label { font-size: 11.5px; font-weight: 700; color: #64748B; text-transform: uppercase; letter-spacing: 0.05em; }
.res-value { font-size: 26px; font-weight: 700; color: #1E3A8A; margin: 4px 0; }
.res-desc { font-size: 13px; color: #334155; }

/* Tombol Utama */
.stButton > button[kind="primary"] { background-color: #2563EB; border: none; color: #FFFFFF; border-radius: 10px; font-weight: 600; padding: 10px 22px; transition: 0.2s; }
.stButton > button[kind="primary"]:hover { background-color: #1D4ED8; }
</style>""", unsafe_allow_html=True)

# ==========================================================
# 2. KONFIGURASI DATASET & MODEL (.pkl)
# ==========================================================
IRIS_BASE = {
    "file": "Dataset_Iris.csv",
    "kolom": (1, 5),
    "target": 5,
    "judul": "Parameter Ukuran Bunga Iris",
    "label": ["Sepal Length (cm)", "Sepal Width (cm)", "Petal Length (cm)", "Petal Width (cm)"],
    "contoh": [5.1, 3.5, 1.4, 0.2],
    "step": [0.1, 0.1, 0.1, 0.1],
}

CONFIG = {
    "Regresi": {
        "tipe": "Regresi",
        "file": "DatasetHargaRumah.xlsx",
        "kolom": (0, 5),
        "target": 5,
        "judul": "Spesifikasi Properti",
        "label": ["Luas Bangunan / Tanah (m²)", "Jumlah Kamar Tidur", "Jumlah Kamar Mandi", "Usia Rumah (tahun)", "Jarak ke Pusat Kota (km)"],
        "contoh": [120, 3, 2, 5, 8.0],
        "step": [5, 1, 1, 1, 0.5],
        "notebook": "SimpleRegresi.ipynb",
        "pkl": "model_regresi.pkl",
    },
    "KNN": {**IRIS_BASE, "tipe": "KNN", "notebook": "knniris.ipynb", "pkl": "model_knn_iris.pkl"},
    "Naive Bayes": {**IRIS_BASE, "tipe": "Naive Bayes", "notebook": "NB_Iris.ipynb", "pkl": "model_nb_iris.pkl"},
}

WARNA_CHART = ["#2563EB", "#64748B", "#0EA5E9"]

# ==========================================================
# 3. SERVICE LAYER (AKSES DATASET & MODEL .PKL)
# ==========================================================
@st.cache_data
def load_dataset(filename):
    path = os.path.join(BASE_DIR, filename)
    if not os.path.isfile(path):
        return None
    return pd.read_excel(path, engine="openpyxl") if filename.endswith(".xlsx") else pd.read_csv(path)


@st.cache_resource
def load_pkl(path, modified_time):
    """Membaca file .pkl hasil training dari notebook (format joblib atau pickle)."""
    data = joblib.load(path)
    if isinstance(data, dict) and "model" in data:
        return data
    return {"model": data, "scaler": None, "skenario": None}


def get_model_data(model_key):
    """Mengambil objek model, scaler, split, dan metrik dari file .pkl."""
    cfg = CONFIG[model_key]
    path = os.path.join(BASE_DIR, cfg["pkl"])

    if not os.path.isfile(path):
        st.error(f"File `{cfg['pkl']}` belum tersedia. Jalankan notebook terkait terlebih dahulu.")
        st.stop()

    try:
        pkg = load_pkl(path, os.path.getmtime(path))
    except Exception as e:
        st.error(f"Gagal memuat `{cfg['pkl']}` ({type(e).__name__}: {e}).")
        st.stop()

    kunci_metrik = {"MAE": "mae", "RMSE": "rmse", "R²": "r2"} if cfg["tipe"] == "Regresi" else {"Akurasi": "akurasi"}
    metrik = {label: float(pkg[k]) for label, k in kunci_metrik.items() if k in pkg}

    return {
        "model": pkg["model"],
        "scaler": pkg.get("scaler"),
        "split": pkg.get("skenario") or "-",
        "metrik": metrik,
        "df": load_dataset(cfg["file"]),
    }


def predict_data(pkg, x_input, proba=False):
    """Menjalankan prediksi (dan transformasi scaler jika ada) dari model .pkl."""
    x_ready = pkg["scaler"].transform(x_input) if pkg["scaler"] is not None else x_input
    model = pkg["model"]
    if hasattr(model, "feature_names_in_"):
        x_ready = pd.DataFrame(x_ready, columns=model.feature_names_in_)
    return model.predict_proba(x_ready) if proba else model.predict(x_ready)


# ==========================================================
# 4. VIEW LAYER (KOMPONEN TAMPILAN / UI)
# ==========================================================
def render_hero(title, subtitle, *tags):
    badges = "".join(f"<span class='tag'>{t}</span>" for t in tags)
    st.markdown(f"<div class='hero'><h1>{title}</h1><p>{subtitle}</p>{badges}</div>", unsafe_allow_html=True)


def render_kpi(col, label, value, note=""):
    col.markdown(
        f"<div class='kpi-card'><p class='kpi-label'>{label}</p>"
        f"<p class='kpi-value'>{value}</p><p class='kpi-note'>{note}</p></div>",
        unsafe_allow_html=True,
    )


def render_result_card(title, value, desc):
    st.markdown(
        f"<div class='res-box'><div class='res-label'>Prediksi {title}</div>"
        f"<div class='res-value'>{value}</div><div class='res-desc'>{desc}</div></div>",
        unsafe_allow_html=True,
    )


def render_input_form(cfg, key_prefix):
    with st.container(border=True):
        st.markdown(f"#### {cfg['judul']}")
        cols = st.columns(2)
        vals = [
            cols[i % 2].number_input(
                label,
                min_value=type(step)(0),
                value=contoh,
                step=step,
                format="%d" if isinstance(step, int) else "%.1f",
                key=f"{key_prefix}_{i}",
            )
            for i, (label, contoh, step) in enumerate(zip(cfg["label"], cfg["contoh"], cfg["step"]))
        ]
    return np.array([vals], dtype=float)


def render_metrics_panel(model_key, pkg):
    cfg = CONFIG[model_key]
    with st.container(border=True):
        st.markdown("#### Performa Model")
        items = [(k, f"{v:.2%}" if k == "Akurasi" else f"{v:.4f}") for k, v in pkg["metrik"].items()]
        if cfg["tipe"] == "KNN" and hasattr(pkg["model"], "n_neighbors"):
            items.append(("Nilai K", str(pkg["model"].n_neighbors)))
        items.append(("Split Data", pkg["split"]))

        cards = "".join(
            f"<div class='metric-item'><p class='metric-item-label'>{label}</p>"
            f"<p class='metric-item-val'>{val}</p></div>"
            for label, val in items
        )
        st.markdown(f"<div class='metric-grid'>{cards}</div>", unsafe_allow_html=True)

        st.caption(f"Evaluasi model {cfg['tipe']} pada data uji")
        if cfg["tipe"] == "Regresi":
            st.dataframe(
                pd.DataFrame({"Fitur": cfg["label"], "Koefisien": np.round(np.ravel(pkg["model"].coef_), 4)}),
                hide_index=True,
                width="stretch",
            )
        elif pkg["df"] is not None:
            fitur_df = pkg["df"].iloc[:, cfg["kolom"][0]:cfg["kolom"][1]]
            st.markdown("**Panduan Rentang Data Latih**")
            st.dataframe(
                pd.DataFrame({
                    "Fitur": cfg["label"],
                    "Minimum": np.round(fitur_df.min().values, 2),
                    "Maksimum": np.round(fitur_df.max().values, 2),
                }),
                hide_index=True,
                width="stretch",
            )


def render_proba_chart(classes, proba):
    fig, ax = plt.subplots(figsize=(5.4, 2.7))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#F8FAFC")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.35)
    bars = ax.barh(classes, proba * 100, color=WARNA_CHART[:len(classes)], height=0.52)
    ax.set_xlim(0, 112)
    ax.set_xlabel("Probabilitas (%)")
    ax.set_title("Distribusi Probabilitas Kelas", fontsize=10, fontweight="bold", color="#0F172A")
    for bar, val in zip(bars, proba * 100):
        ax.text(val + 1.5, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=9, color="#1E293B")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def render_regression_chart(df, luas, pred):
    fig, ax = plt.subplots(figsize=(7.5, 3.3))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#F8FAFC")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.scatter(df["luas_m2"], df["harga_juta"], alpha=0.4, color="#2563EB", label="Data Historis")
    ax.scatter(luas, pred, color="#DC2626", marker="D", s=110, edgecolor="white", linewidth=1.2, label="Prediksi Anda", zorder=5)
    ax.set_xlabel("Luas (m²)")
    ax.set_ylabel("Harga (Juta Rp)")
    ax.set_title("Posisi Prediksi terhadap Sebaran Luas & Harga", fontsize=10, fontweight="bold", color="#0F172A")
    ax.legend(fontsize=8.5)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


# ==========================================================
# 5. CONTROLLER LAYER (HALAMAN-HALAMAN APLIKASI)
# ==========================================================
def page_beranda():
    render_hero("Aplikasi Prediksi Machine Learning", "Estimasi harga rumah dan klasifikasi spesies bunga Iris dalam satu antarmuka web.", "Regresi Linear", "KNN", "Naive Bayes")
    df_r = load_dataset("DatasetHargaRumah.xlsx")
    df_i = load_dataset("Dataset_Iris.csv")

    k1, k2, k3 = st.columns(3)
    render_kpi(k1, "Dataset Harga Rumah", f"{len(df_r):,} baris" if df_r is not None else "-", "5 fitur properti numerik")
    render_kpi(k2, "Dataset Bunga Iris", f"{len(df_i):,} baris" if df_i is not None else "-", "3 kelas spesies bunga")
    render_kpi(k3, "Model Tersedia", "3 Model", "Regresi, KNN, dan Naive Bayes")

    st.write("")
    c1, c2 = st.columns(2)
    with c1, st.container(border=True):
        st.markdown("#### Distribusi Kelas Dataset Iris")
        if df_i is not None:
            st.bar_chart(df_i.iloc[:, CONFIG["KNN"]["target"]].value_counts(), color="#2563EB")
    with c2, st.container(border=True):
        st.markdown("#### Ringkasan Harga Rumah (Juta Rp)")
        if df_r is not None:
            harga = df_r.iloc[:, CONFIG["Regresi"]["target"]]
            st.dataframe(
                pd.DataFrame({
                    "Statistik": ["Termurah", "Rata-rata", "Median", "Termahal"],
                    "Harga (Juta Rp)": [f"{f(harga):,.1f}" for f in (np.min, np.mean, np.median, np.max)],
                }),
                hide_index=True,
                width="stretch",
            )

    st.write("")
    tab1, tab2 = st.tabs(["Pratinjau Harga Rumah", "Pratinjau Bunga Iris"])
    if df_r is not None:
        tab1.dataframe(df_r.head(10), width="stretch")
    if df_i is not None:
        tab2.dataframe(df_i.head(10), width="stretch")


def page_regresi():
    cfg = CONFIG["Regresi"]
    render_hero("Regresi Linear — Harga Rumah", "Estimasi harga properti berdasarkan lima parameter utama.", "Regresi Linear", "Estimasi Numerik")
    pkg = get_model_data("Regresi")

    kiri, kanan = st.columns([1.15, 1], gap="large")
    with kiri:
        x_in = render_input_form(cfg, "reg")
        submit = st.button("Prediksi Harga Rumah", type="primary", use_container_width=True)
    with kanan:
        render_metrics_panel("Regresi", pkg)

    if submit:
        pred = float(np.ravel(predict_data(pkg, x_in))[0])
        render_result_card("Harga Rumah", f"Rp {pred:,.2f} Juta", f"Setara estimasi nilai penuh sekitar <b>Rp {pred * 1_000_000:,.0f}</b>")
        if pkg["df"] is not None:
            with st.container(border=True):
                render_regression_chart(pkg["df"], x_in[0, 0], pred)

    if pkg["df"] is not None:
        with st.expander("Lihat dataset lengkap"):
            st.dataframe(pkg["df"], width="stretch")


def page_klasifikasi(model_key):
    cfg = CONFIG[model_key]
    render_hero(f"{model_key} — Bunga Iris", f"Klasifikasi spesies bunga Iris menggunakan algoritma {model_key}.", model_key, "Klasifikasi")
    pkg = get_model_data(model_key)

    kiri, kanan = st.columns([1.15, 1], gap="large")
    with kiri:
        x_in = render_input_form(cfg, model_key)
        submit = st.button(f"Prediksi dengan {model_key}", type="primary", use_container_width=True)
    with kanan:
        render_metrics_panel(model_key, pkg)

    if submit:
        hasil = predict_data(pkg, x_in)[0]
        proba = predict_data(pkg, x_in, proba=True)[0]
        c1, c2 = st.columns([1, 1.35])
        with c1:
            render_result_card(model_key, str(hasil), f"Tingkat keyakinan model: <b>{proba.max() * 100:.1f}%</b>")
        with c2, st.container(border=True):
            render_proba_chart(pkg["model"].classes_, proba)

    if pkg["df"] is not None:
        with st.expander("Lihat dataset lengkap"):
            st.dataframe(pkg["df"], width="stretch")


# ==========================================================
# 6. ROUTER UTAMA (NAVIGASI SIDEBAR)
# ==========================================================
def main():
    with st.sidebar:
        st.markdown(
            "<div class='brand'><p class='brand-title'>Prediksi ML</p>"
            "<p class='brand-sub'>Harga Rumah & Klasifikasi Iris</p></div>",
            unsafe_allow_html=True,
        )
        halaman = st.radio("Menu Navigasi", ["Beranda", "Regresi", "KNN", "Naive Bayes"])
        st.divider()
        st.caption("Sistem Prediksi Machine Learning")

    if halaman == "Beranda":
        page_beranda()
    elif halaman == "Regresi":
        page_regresi()
    elif halaman in ("KNN", "Naive Bayes"):
        page_klasifikasi(halaman)


if __name__ == "__main__":
    main()