import os
import joblib
import pandas as pd
import streamlit as st
from datetime import datetime


def render():

    # ==========================================================
    # TAHAP 10 - SIMPAN MODEL
    # ==========================================================

    st.markdown("---")

    st.markdown("""
    <div class="section-header">
        <h2> Tahap 10 — Simpan Model</h2>
        <p>Menyimpan model final beserta informasi dan hasil evaluasinya.</p>
    </div>
    """, unsafe_allow_html=True)

    if (
        st.session_state.get("final_training_complete", False)
        and st.session_state.get("evaluation_complete", False)
    ):

        final_model = st.session_state["final_model"]
        metrics = st.session_state["evaluation_metrics"]
        cm = st.session_state["confusion_matrix"]

        feature_names = list(st.session_state["X_train"].columns)

        st.markdown("### Informasi Model")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Algoritma", "Manual AdaBoost")

        with col2:
            st.metric("Jumlah Stump", len(final_model.stumps))

        with col3:
            st.metric("Jumlah Fitur", len(feature_names))

        st.write("**Nama file:** `adaboost_final.pkl`")
        st.write("**Lokasi:** `models/adaboost_final.pkl`")

        st.info(
            "Model akan disimpan bersama daftar fitur, "
            "metrik evaluasi, dan Confusion Matrix."
        )

        if st.button(
            " Simpan Model Final",
            key="btn_save_model",
            use_container_width=True
        ):

            try:
                # Menentukan lokasi folder project
                # File ini ada di views/tahapan/, jadi naik 3 level ke folder project
                BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

                # Membuat folder models jika belum tersedia
                model_dir = os.path.join(BASE_DIR, "models")
                os.makedirs(model_dir, exist_ok=True)

                model_path = os.path.join(
                    model_dir,
                    "adaboost_final.pkl"
                )

                # Membuat model artifact
                model_artifact = {
                    "model": final_model,
                    "feature_names": feature_names,
                    "metrics": metrics,
                    "confusion_matrix": cm,
                    "labels": [-1, 1],
                    "n_estimators": len(final_model.stumps),
                    "saved_at": datetime.now().strftime(
                        "%Y-%m-%d %H:%M:%S"
                    )
                }

                # Menyimpan artifact
                joblib.dump(model_artifact, model_path)

                st.session_state["model_saved"] = True
                st.session_state["saved_model_path"] = model_path

                # Bersihkan cache agar Dashboard dan Informasi Model
                # membaca artifact terbaru setelah penyimpanan.
                st.cache_resource.clear()
                st.rerun()

            except Exception as e:
                st.error(f"Gagal menyimpan model: {e}")

        # Menampilkan status penyimpanan
        if st.session_state.get("model_saved", False):

            st.markdown("---")
            st.markdown("### Status Penyimpanan")

            st.success("Model berhasil disimpan ke folder project.")

            st.code(
                st.session_state["saved_model_path"],
                language="text"
            )

            st.markdown("### Komponen Model Artifact")

            artifact_info = pd.DataFrame({
                "Komponen": [
                    "Model Manual AdaBoost",
                    "Daftar Fitur",
                    "Metrik Evaluasi",
                    "Confusion Matrix",
                    "Label Kelas",
                    "Jumlah Estimator",
                    "Waktu Penyimpanan"
                ],
                "Keterangan": [
                    "Model hasil training final",
                    f"{len(feature_names)} fitur",
                    "Accuracy, Precision, Recall, F1-Score",
                    "Hasil evaluasi data testing",
                    "-1 dan +1",
                    f"{len(final_model.stumps)} Decision Stump",
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                ]
            })

            st.dataframe(
                artifact_info,
                use_container_width=True,
                hide_index=True
            )

            st.success(
                "Model siap digunakan kembali pada aplikasi Streamlit."
            )

    else:
        st.warning(
            "Selesaikan Training Final dan Evaluasi Model terlebih dahulu."
        )
