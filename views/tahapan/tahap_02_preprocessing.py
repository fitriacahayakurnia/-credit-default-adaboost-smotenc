import streamlit as st

from src.preprocessing import clean_dataset, prepare_features_target


def render():

    # ==========================================================
    # TAHAP 2 - PREPROCESSING DATASET
    # ==========================================================

    st.markdown("---")

    st.markdown("""
    <div class="section-header">
        <h2>Tahap 2 — Preprocessing Dataset</h2>
        <p>Membersihkan dan mempersiapkan data sebelum proses pemodelan.</p>
    </div>
    """, unsafe_allow_html=True)

    if st.session_state.get("upload_complete", False):

        uploaded_df = st.session_state["uploaded_df"]

        st.markdown("### Ringkasan Dataset Sebelum Preprocessing")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Jumlah Baris", f"{uploaded_df.shape[0]:,}")

        with col2:
            st.metric("Jumlah Kolom", uploaded_df.shape[1])

        with col3:
            st.metric(
                "Missing Value",
                f"{uploaded_df.isnull().sum().sum():,}"
            )

        st.markdown("### Jalankan Preprocessing")

        st.write("""
        Klik tombol berikut untuk menjalankan proses preprocessing
        menggunakan fungsi yang telah dibuat pada modul
        `src/preprocessing.py`.
        """)

        if st.button(
            "Jalankan Preprocessing",
            key="btn_preprocessing",
            use_container_width=True
        ):

            with st.spinner("Sedang melakukan preprocessing dataset..."):

                try:
                    # Membersihkan dataset
                    clean_df = clean_dataset(uploaded_df.copy())

                    # Memisahkan fitur dan target
                    X, y, categorical_indices = prepare_features_target(
                        clean_df
                    )

                    # Menyimpan hasil preprocessing
                    st.session_state["clean_df"] = clean_df
                    st.session_state["X"] = X
                    st.session_state["y"] = y
                    st.session_state["categorical_indices"] = categorical_indices
                    st.session_state["preprocessing_complete"] = True

                    st.success("Preprocessing berhasil dilakukan!")

                except Exception as e:
                    st.error(f"Terjadi kesalahan saat preprocessing: {e}")

        # Menampilkan hasil preprocessing
        if st.session_state.get("preprocessing_complete", False):

            clean_df = st.session_state["clean_df"]
            X = st.session_state["X"]
            y = st.session_state["y"]

            st.markdown("---")
            st.markdown("### Hasil Preprocessing")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric("Jumlah Data Bersih", f"{len(clean_df):,}")

            with col2:
                st.metric("Jumlah Fitur (X)", X.shape[1])

            with col3:
                st.metric("Jumlah Target (y)", len(y))

            st.markdown("### Distribusi Target")

            target_distribution = (
                y.value_counts()
                .rename(index={
                    -1: "Tidak Default",
                    1: "Default"
                })
            )

            st.bar_chart(target_distribution)

            st.markdown("### Preview Data Setelah Preprocessing")

            preview_df = X.copy()
            preview_df["Target"] = y

            st.dataframe(
                preview_df.head(10),
                use_container_width=True
            )

            st.markdown("### Informasi Fitur")

            st.write("Daftar fitur yang digunakan:")
            st.write(list(X.columns))

            st.write(
                "Indeks fitur kategorikal untuk SMOTENC:",
                st.session_state["categorical_indices"]
            )

            st.success(
                "Dataset siap digunakan untuk tahap berikutnya, yaitu Train-Test Split."
            )

    else:
        st.warning(
            "Silakan upload dan simpan dataset terlebih dahulu pada Tahap 1."
        )
