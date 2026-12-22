import streamlit as st
from sklearn.model_selection import train_test_split


def render():

    # ==========================================================
    # TAHAP 3 - TRAIN TEST SPLIT
    # ==========================================================

    st.markdown("---")

    st.markdown("""
    <div class="section-header">
        <h2>Tahap 3 — Train-Test Split</h2>
        <p>Membagi dataset menjadi data training dan testing secara stratified.</p>
    </div>
    """, unsafe_allow_html=True)

    if st.session_state.get("preprocessing_complete", False):

        X = st.session_state["X"]
        y = st.session_state["y"]

        st.markdown("### Konfigurasi Pembagian Data")

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Data Training", "80%")

        with col2:
            st.metric("Data Testing", "20%")

        st.write("""
        Pembagian data menggunakan konfigurasi:
        - Test size: 20%
        - Random state: 42
        - Stratify: y
        """)

        if st.button(
            " Jalankan Train-Test Split",
            key="btn_split",
            use_container_width=True
        ):

            with st.spinner("Sedang membagi dataset..."):

                try:
                    X_train, X_test, y_train, y_test = train_test_split(
                        X,
                        y,
                        test_size=0.20,
                        random_state=42,
                        stratify=y
                    )

                    st.session_state["X_train"] = X_train
                    st.session_state["X_test"] = X_test
                    st.session_state["y_train"] = y_train
                    st.session_state["y_test"] = y_test
                    st.session_state["split_complete"] = True

                    st.success("Train-Test Split berhasil dilakukan!")

                except Exception as e:
                    st.error(f"Terjadi kesalahan: {e}")

        if st.session_state.get("split_complete", False):

            X_train = st.session_state["X_train"]
            X_test = st.session_state["X_test"]
            y_train = st.session_state["y_train"]
            y_test = st.session_state["y_test"]

            st.markdown("---")
            st.markdown("### Hasil Pembagian Dataset")

            col1, col2 = st.columns(2)

            with col1:
                st.metric("Jumlah Data Training", f"{len(X_train):,}")
                st.caption(f"Jumlah fitur: {X_train.shape[1]}")

            with col2:
                st.metric("Jumlah Data Testing", f"{len(X_test):,}")
                st.caption(f"Jumlah fitur: {X_test.shape[1]}")

            st.markdown("### Distribusi Kelas Data Training")

            train_distribution = (
                y_train.value_counts()
                .rename(index={
                    -1: "Tidak Default",
                    1: "Default"
                })
            )

            st.bar_chart(train_distribution)

            st.markdown("### Distribusi Kelas Data Testing")

            test_distribution = (
                y_test.value_counts()
                .rename(index={
                    -1: "Tidak Default",
                    1: "Default"
                })
            )

            st.bar_chart(test_distribution)

            st.markdown("### Preview Data Training")

            train_preview = X_train.copy()
            train_preview["Target"] = y_train

            st.dataframe(
                train_preview.head(10),
                use_container_width=True
            )

            st.success(
                "Data berhasil dibagi dan siap digunakan untuk tahap SMOTENC."
            )

    else:
        st.warning(
            "Selesaikan tahap Preprocessing terlebih dahulu."
        )
