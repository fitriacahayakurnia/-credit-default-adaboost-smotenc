import io
import streamlit as st
from contextlib import redirect_stdout

from src.adaboost_manual import ManualAdaBoost


def render():

    # ==========================================================
    # TAHAP 5 - MANUAL ADABOOST
    # ==========================================================

    st.markdown("---")

    st.markdown("""
    <div class="section-header">
        <h2>Tahap 5 — Implementasi Manual AdaBoost</h2>
        <p>Membangun model AdaBoost menggunakan Decision Stump sebagai weak learner.</p>
    </div>
    """, unsafe_allow_html=True)

    if st.session_state.get("smotenc_complete", False):

        X_balanced = st.session_state["X_train_balanced"]
        y_balanced = st.session_state["y_train_balanced"]

        st.markdown("### Konfigurasi Model")

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Algoritma", "Manual AdaBoost")

        with col2:
            st.metric("Jumlah Iterasi", "4 Stump")

        st.markdown("""
        <style>
        div[data-testid="stMarkdownContainer"] ul,
        div[data-testid="stMarkdownContainer"] ul li {
            color: #000000 !important;
        }
        </style>
        """, unsafe_allow_html=True)

        st.markdown("""
        **Konfigurasi pemodelan:**

        - Weak Learner: Decision Stump
        - Jumlah Estimator: 4
        - Bobot awal: 1/N
        - Pembaruan bobot: Berdasarkan kesalahan prediksi
        - Final Prediction: Weighted Voting
        """)

        st.markdown("### Proses Training Manual AdaBoost")

        if st.button(
            "Jalankan Manual AdaBoost",
            key="btn_adaboost",
            use_container_width=True
        ):

            with st.spinner("Model sedang dilatih..."):

                try:
                    model = ManualAdaBoost(n_estimators=4)

                    # Menangkap informasi setiap iterasi
                    log_output = io.StringIO()

                    with redirect_stdout(log_output):
                        model.fit(X_balanced, y_balanced)

                    training_log = log_output.getvalue()

                    # Menyimpan model dan hasil training
                    st.session_state["manual_model"] = model
                    st.session_state["training_log"] = training_log
                    st.session_state["adaboost_complete"] = True

                    st.success(
                        "Training Manual AdaBoost berhasil!"
                    )

                except Exception as e:
                    st.error(
                        f"Terjadi kesalahan saat training AdaBoost: {e}"
                    )

        # MENAMPILKAN HASIL TRAINING

        if st.session_state.get("adaboost_complete", False):

            st.markdown("---")
            st.markdown("### Log Proses Training")

            st.write("""
            Berikut merupakan keluaran dari implementasi
            Manual AdaBoost selama proses pembentukan weak learner.
            """)

            st.code(
                st.session_state["training_log"],
                language="text"
            )

            st.markdown("### Status Model")

            st.success(
                "Model Manual AdaBoost berhasil dibentuk dan disimpan "
                "dalam session aplikasi."
            )

            st.info(
                "Model ini akan digunakan pada tahap Cross-Validation "
                "dan Training Final."
            )

    else:
        st.warning(
            "Selesaikan tahap SMOTENC terlebih dahulu."
        )
