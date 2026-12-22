import streamlit as st
import pandas as pd


def render():

    # UPLOAD DATASET

    st.subheader("1. Upload Dataset")

    st.write(
        "Unggah dataset dalam format CSV yang akan "
        "digunakan untuk proses pemodelan AdaBoost."
    )

    uploaded_file = st.file_uploader(
        "Pilih file dataset CSV",
        type=["csv"],
        help="Gunakan dataset UCI Default of Credit Card Clients."
    )

    if uploaded_file is not None:

        try:
            # Membaca CSV dengan deteksi delimiter
            uploaded_df = pd.read_csv(
                uploaded_file,
                sep=None,
                engine="python"
            )

            # Membersihkan nama kolom
            uploaded_df.columns = (
                uploaded_df.columns.astype(str).str.strip()
            )

            target_column = "default.payment.next.month"

            st.success("Dataset berhasil diunggah!")

            st.divider()

            # INFORMASI DATASET

            st.markdown("### Informasi Dataset")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Jumlah Baris",
                    f"{len(uploaded_df):,}"
                )

            with col2:
                st.metric(
                    "Jumlah Kolom",
                    len(uploaded_df.columns)
                )

            with col3:
                st.metric(
                    "Missing Value",
                    f"{uploaded_df.isnull().sum().sum():,}"
                )

            st.caption(
                f"Nama file: {uploaded_file.name}"
            )

            st.divider()

            # PREVIEW DATASET

            st.markdown("### Preview Dataset")

            st.dataframe(
                uploaded_df.head(10),
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                "Menampilkan 10 baris pertama dari dataset."
            )

            st.divider()

            # VALIDASI DATASET

            st.markdown("### Validasi Dataset")

            if target_column in uploaded_df.columns:

                target_values = set(
                    uploaded_df[target_column].dropna().unique()
                )

                if target_values.issubset({0, 1}):

                    st.success(
                        "Kolom target ditemukan dan nilai kelas valid."
                    )

                    st.write("**Distribusi kelas target:**")

                    target_distribution = (
                        uploaded_df[target_column]
                        .value_counts()
                        .sort_index()
                    )

                    distribution_df = pd.DataFrame({
                        "Status": [
                            "Tidak Default",
                            "Default"
                        ],
                        "Jumlah": [
                            target_distribution.get(0, 0),
                            target_distribution.get(1, 0)
                        ]
                    })

                    col1, col2 = st.columns(2)

                    with col1:
                        st.dataframe(
                            distribution_df,
                            use_container_width=True,
                            hide_index=True
                        )

                    with col2:
                        st.bar_chart(
                            distribution_df.set_index("Status")
                        )

                    if uploaded_df.empty:
                        st.error("Dataset tidak memiliki data.")

                    elif uploaded_df[target_column].isnull().any():
                        st.error(
                            "Kolom target memiliki nilai kosong. "
                            "Dataset perlu diperiksa."
                        )

                    else:
                        if st.button(
                            "Gunakan Dataset Ini",
                            use_container_width=True
                        ):

                            st.session_state["uploaded_df"] = (
                                uploaded_df.copy()
                            )

                            st.session_state["uploaded_filename"] = (
                                uploaded_file.name
                            )

                            st.session_state["upload_complete"] = True

                            st.success(
                                "Dataset berhasil disimpan "
                                "untuk tahap berikutnya!"
                            )

                else:
                    st.error(
                        "Nilai target harus menggunakan kelas 0 dan 1."
                    )

            else:
                st.error(
                    f"Kolom target '{target_column}' tidak ditemukan. "
                    "Periksa kembali dataset yang diunggah."
                )

        except Exception as e:

            st.error(
                f"Dataset gagal dibaca: {e}"
            )

    else:

        st.info(
            "Silakan unggah dataset CSV untuk memulai "
            "proses pemodelan."
        )

    # STATUS DATASET

    st.divider()

    st.markdown("### Status Upload")

    if st.session_state.get("upload_complete", False):

        st.success(
            f"Dataset aktif: "
            f"{st.session_state['uploaded_filename']}"
        )

        st.caption(
            "Dataset sudah tersimpan di session dan siap "
            "digunakan pada tahap Preprocessing."
        )

    else:

        st.warning(
            "Belum ada dataset yang dikonfirmasi."
        )
