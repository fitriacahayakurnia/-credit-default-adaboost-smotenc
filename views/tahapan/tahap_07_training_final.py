import io
import pandas as pd
import streamlit as st
from contextlib import redirect_stdout

from src.adaboost_manual import ManualAdaBoost


def render():

    # ==========================================================
    # TAHAP 7 - TRAINING FINAL
    # ==========================================================

    st.markdown("---")

    st.markdown("""
    <div class="section-header">
        <h2> Tahap 7 — Training Final Model</h2>
        <p>Melatih model Manual AdaBoost menggunakan seluruh data training yang telah diseimbangkan.</p>
    </div>
    """, unsafe_allow_html=True)

    if (
        st.session_state.get("smotenc_complete", False)
        and st.session_state.get("cv_complete", False)
    ):

        X_balanced = st.session_state["X_train_balanced"]
        y_balanced = st.session_state["y_train_balanced"]

        st.markdown("### Informasi Training Final")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Data Training", f"{len(X_balanced):,}")

        with col2:
            st.metric("Jumlah Fitur", X_balanced.shape[1])

        with col3:
            st.metric("Jumlah Estimator", "4 Stump")

        st.info(
            "Model final akan dilatih menggunakan seluruh data training "
            "hasil SMOTENC. Data testing tidak digunakan dalam proses ini."
        )

        st.markdown("### Konfigurasi Model")

        st.write("""
        - Algoritma: Manual AdaBoost
        - Weak Learner: Decision Stump
        - Jumlah Estimator: 4
        - Data: Seluruh data training hasil SMOTENC
        """)

        if st.button(
            "Jalankan Training Final",
            key="btn_final_training",
            use_container_width=True
        ):

            with st.spinner("Sedang melatih model final..."):

                try:
                    final_model = ManualAdaBoost(n_estimators=4)

                    log_output = io.StringIO()

                    with redirect_stdout(log_output):
                        final_model.fit(X_balanced, y_balanced)

                    final_training_log = log_output.getvalue()

                    # Menyimpan model final ke session
                    st.session_state["final_model"] = final_model
                    st.session_state["final_training_log"] = final_training_log
                    st.session_state["final_training_complete"] = True

                    st.success("Training final berhasil dilakukan!")

                except Exception as e:
                    st.error(
                        f"Terjadi kesalahan saat training final: {e}"
                    )

        # MENAMPILKAN HASIL TRAINING FINAL

        if st.session_state.get("final_training_complete", False):

            final_model = st.session_state["final_model"]

            st.markdown("---")
            st.markdown("### Hasil Training Final")

            st.success("Model final berhasil dibangun.")

            st.markdown("### Log Training")

            st.code(
                st.session_state["final_training_log"],
                language="text"
            )

            st.markdown("### Informasi Weak Learner")

            stump_data = []
            for i, stump in enumerate(final_model.stumps, start=1):

                if stump["split_type"] == "threshold":
                    split_value = stump["threshold"]
                else:
                    split_value = stump["category_value"]

                stump_data.append({
                    "Iterasi": i,
                    "Fitur": stump["feature_name"],
                    "Jenis Pemisahan": stump["split_type"],
                    "Nilai Pemisahan": split_value,
                    "Polarity": stump["polarity"],
                    "Weighted Error": stump["error"],
                    "Alpha": stump["alpha"]
                })

            stump_df = pd.DataFrame(stump_data)

            st.dataframe(
                stump_df,
                use_container_width=True,
                hide_index=True
            )

            st.success(
                "Model final siap digunakan untuk tahap Testing."
            )

    else:
        st.warning(
            "Selesaikan tahap SMOTENC dan Cross-Validation terlebih dahulu."
        )
