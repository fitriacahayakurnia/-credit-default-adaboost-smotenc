import pandas as pd
import streamlit as st


def render():

    # ==========================================================
    # TAHAP 8 - TESTING MODEL
    # ==========================================================

    st.markdown("---")

    st.markdown("""
    <div class="section-header">
        <h2>Tahap 8 — Testing Model</h2>
        <p>Menguji kemampuan model final dalam memprediksi data yang belum pernah dilihat.</p>
    </div>
    """, unsafe_allow_html=True)

    if st.session_state.get("final_training_complete", False):

        final_model = st.session_state["final_model"]
        X_test = st.session_state["X_test"]
        y_test = st.session_state["y_test"]

        st.markdown("### Informasi Data Testing")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Jumlah Data Testing", f"{len(X_test):,}")

        with col2:
            st.metric("Jumlah Fitur", X_test.shape[1])

        with col3:
            st.metric("Jumlah Kelas", y_test.nunique())

        st.info(
            "Data testing merupakan data asli yang tidak digunakan "
            "dalam proses SMOTENC maupun training model."
        )

        st.markdown("### Jalankan Pengujian Model")

        if st.button(
            "Jalankan Testing",
            key="btn_testing",
            use_container_width=True
        ):

            with st.spinner("Model sedang melakukan prediksi..."):

                try:
                    # Prediksi data testing
                    y_pred = final_model.predict(X_test)

                    # Simpan hasil prediksi
                    st.session_state["y_pred"] = y_pred
                    st.session_state["testing_complete"] = True

                    st.success("Testing model berhasil dilakukan!")

                except Exception as e:
                    st.error(f"Terjadi kesalahan saat testing: {e}")

        # MENAMPILKAN HASIL TESTING

        if st.session_state.get("testing_complete", False):

            y_pred = st.session_state["y_pred"]

            st.markdown("---")
            st.markdown("### Hasil Prediksi Data Testing")

            prediction_df = pd.DataFrame({
                "Target Aktual": y_test.values,
                "Hasil Prediksi": y_pred
            })

            prediction_df["Status Aktual"] = (
                prediction_df["Target Aktual"]
                .map({
                    -1: "Tidak Default",
                    1: "Default"
                })
            )

            prediction_df["Status Prediksi"] = (
                prediction_df["Hasil Prediksi"]
                .map({
                    -1: "Tidak Default",
                    1: "Default"
                })
            )

            st.dataframe(
                prediction_df.head(20),
                use_container_width=True,
                hide_index=True
            )

            # Menghitung jumlah prediksi
            total_correct = (y_test.values == y_pred).sum()
            total_wrong = len(y_test) - total_correct

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Total Data",
                    f"{len(y_test):,}"
                )

            with col2:
                st.metric(
                    "Prediksi Benar",
                    f"{total_correct:,}"
                )

            with col3:
                st.metric(
                    "Prediksi Salah",
                    f"{total_wrong:,}"
                )

            st.markdown("### Distribusi Hasil Prediksi")

            prediction_distribution = (
                prediction_df["Status Prediksi"]
                .value_counts()
            )

            st.bar_chart(prediction_distribution)

            st.success(
                "Pengujian selesai. Hasil prediksi siap digunakan "
                "untuk tahap evaluasi model."
            )

    else:
        st.warning(
            "Selesaikan tahap Training Final terlebih dahulu."
        )
