import streamlit as st

from styles import inject_css
from loaders import load_model, load_dataset
from sidebar import render_sidebar
from views import dashboard, alur_modeling, informasi_model


# =====================================================
# KONFIGURASI
# =====================================================

st.set_page_config(
    page_title="AdaBoost Credit Card",
    page_icon="💜",
    layout="wide"
)

inject_css()


# =====================================================
# MEMUAT MODEL DAN DATASET
# =====================================================

artifact = load_model()
model = artifact["model"]
metrics = artifact["metrics"]
cm = artifact["confusion_matrix"]

# Dashboard memakai dataset yang diunggah pada sesi aktif,
# jika belum ada upload maka memakai dataset bawaan project.
if "uploaded_df" in st.session_state:
    df = st.session_state["uploaded_df"]
else:
    df = load_dataset()

feature_names = artifact["feature_names"]


# =====================================================
# SIDEBAR
# =====================================================

menu = render_sidebar()


# =====================================================
# ROUTING HALAMAN
# =====================================================

if menu == "Dashboard":
    dashboard.render(df, artifact, metrics, cm, feature_names)

elif menu == "Alur Proses Modeling":
    alur_modeling.render()

elif menu == "Informasi Model":
    informasi_model.render(artifact, feature_names, model)
