import streamlit as st

from views.tahapan import (
    tahap_01_upload_dataset,
    tahap_02_preprocessing,
    tahap_03_train_test_split,
    tahap_04_smotenc,
    tahap_05_manual_adaboost,
    tahap_06_cross_validation,
    tahap_07_training_final,
    tahap_08_testing,
    tahap_09_evaluasi,
    tahap_10_simpan_model
)


# =====================================================
# HALAMAN ALUR PROSES MODELING
# =====================================================

def render():

    st.markdown("""
    <div class="hero">
        <h1> Alur Proses Modeling</h1>
        <p>
        Ikuti seluruh tahapan pembangunan model
        Manual AdaBoost mulai dari upload dataset
        hingga model siap digunakan.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # PROGRESS TAHAPAN

    st.subheader(" Tahapan Pemodelan")

    stages = [
        "Upload Dataset",
        "Preprocessing",
        "Split Data",
        "SMOTENC",
        "Manual AdaBoost",
        "Cross-Validation",
        "Training Final",
        "Testing",
        "Evaluasi",
        "Simpan Model",
        "Aplikasi Streamlit"
    ]

    st.progress(1 / len(stages))

    st.caption("Tahap 1 dari 11 — Upload Dataset")

    st.divider()

    tahap_01_upload_dataset.render()
    tahap_02_preprocessing.render()
    tahap_03_train_test_split.render()
    tahap_04_smotenc.render()
    tahap_05_manual_adaboost.render()
    tahap_06_cross_validation.render()
    tahap_07_training_final.render()
    tahap_08_testing.render()
    tahap_09_evaluasi.render()
    tahap_10_simpan_model.render()
