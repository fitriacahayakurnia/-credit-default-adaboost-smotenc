import streamlit as st
import pandas as pd

from src.balancing import balance_training_data


def render():

    # ==========================================================
    # TAHAP 4 - SMOTENC
    # ==========================================================

    st.markdown("---")

    st.markdown("""
    <div class="section-header">
        <h2> Tahap 4 — Data Balancing dengan SMOTENC</h2>
        <p>Menyeimbangkan distribusi kelas pada data training.</p>
    </div>
    """, unsafe_allow_html=True)

    if st.session_state.get("split_complete", False):

        X_train = st.session_state["X_train"]
        y_train = st.session_state["y_train"]
        categorical_indices = st.session_state["categorical_indices"]

        st.markdown("### Distribusi Kelas Sebelum Balancing")

        before_distribution = (
            y_train.value_counts()
            .rename(index={
                -1: "Tidak Default",
                1: "Default"
            })
        )

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Tidak Default",
                f"{int((y_train == -1).sum()):,}"
            )

        with col2:
            st.metric(
                "Default",
                f"{int((y_train == 1).sum()):,}"
            )

        st.bar_chart(before_distribution)

        st.markdown("### ⚙️ Konfigurasi SMOTENC")

        st.write("""
        Metode balancing menggunakan konfigurasi berikut:

        - Algoritma: SMOTENC
        - Random State: 42
        - Fitur kategorikal: Mengikuti indeks fitur dari preprocessing
        - Data yang diseimbangkan: Data training saja
        """)

        if st.button(
            "Jalankan SMOTENC",
            key="btn_smotenc",
            use_container_width=True
        ):

            with st.spinner("Sedang melakukan balancing data training..."):

                try:
                    X_train_balanced, y_train_balanced = (
                        balance_training_data(
                            X_train,
                            y_train,
                            categorical_indices
                        )
                    )

                    st.session_state["X_train_balanced"] = (
                        X_train_balanced
                    )

                    st.session_state["y_train_balanced"] = (
                        y_train_balanced
                    )

                    st.session_state["smotenc_complete"] = True

                    st.success(
                        "Balancing menggunakan SMOTENC berhasil!"
                    )

                except Exception as e:
                    st.error(
                        f"Terjadi kesalahan saat SMOTENC: {e}"
                    )

        # MENAMPILKAN HASIL BALANCING

        if st.session_state.get("smotenc_complete", False):

            X_balanced = st.session_state["X_train_balanced"]
            y_balanced = st.session_state["y_train_balanced"]

            st.markdown("---")
            st.markdown("### Hasil Setelah Balancing")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Data Sebelum",
                    f"{len(X_train):,}"
                )

            with col2:
                st.metric(
                    "Data Setelah",
                    f"{len(X_balanced):,}"
                )

            with col3:
                st.metric(
                    "Jumlah Fitur",
                    X_balanced.shape[1]
                )

            st.markdown("### Perbandingan Distribusi Kelas")

            after_distribution = (
                y_balanced.value_counts()
                .rename(index={
                    -1: "Tidak Default",
                    1: "Default"
                })
            )

            comparison_df = pd.DataFrame({
                "Sebelum SMOTENC": before_distribution,
                "Setelah SMOTENC": after_distribution
            }).fillna(0).astype(int)

            st.dataframe(
                comparison_df,
                use_container_width=True
            )

            st.bar_chart(comparison_df)

            st.markdown("### Preview Data Training Setelah SMOTENC")

            balanced_preview = X_balanced.copy()
            balanced_preview["Target"] = y_balanced

            st.dataframe(
                balanced_preview.head(10),
                use_container_width=True
            )

            st.success(
                "Data training sudah seimbang dan siap digunakan "
                "untuk proses Manual AdaBoost."
            )

    else:
        st.warning(
            "Selesaikan tahap Train-Test Split terlebih dahulu."
        )
