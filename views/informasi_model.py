import streamlit as st
import pandas as pd


# =====================================================
# HALAMAN INFORMASI MODEL
# =====================================================

def render(artifact, feature_names, model):

    st.markdown("""
    <div class="hero">
        <h1>Informasi Model AdaBoost</h1>
        <p>
        Kenali konfigurasi model dan Decision Stump
        yang terbentuk selama proses pelatihan.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Konfigurasi Model")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Jumlah Iterasi", artifact["n_estimators"])
        st.metric("Jumlah Fitur", len(feature_names))

    with col2:
        st.metric("Weak Learner", "Decision Stump")
        st.metric("Balancing", "SMOTENC")

    st.markdown("""
    <div class="section-card">
        <b>Algoritma:</b> Manual AdaBoost<br><br>
        <b>Weak Learner:</b> Decision Stump<br><br>
        <b>Metode Balancing:</b> SMOTENC<br><br>
        <b>Pembagian Data:</b> 80% Training dan 20% Testing
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.subheader("Daftar Fitur")

    feature_df = pd.DataFrame({
        "No": range(1, len(feature_names) + 1),
        "Nama Fitur": feature_names
    })

    st.dataframe(
        feature_df,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Hasil Decision Stump")

    stump_data = []

    for i, stump in enumerate(model.stumps, start=1):

        if stump["split_type"] == "threshold":
            pemisahan = (
                f"Threshold <= {stump['threshold']:.4f}"
            )
        else:
            pemisahan = (
                f"Kategori = {stump['category_value']}"
            )

        stump_data.append({
            "Iterasi": i,
            "Fitur": stump["feature_name"],
            "Jenis Pemisahan": stump["split_type"],
            "Aturan Pemisahan": pemisahan,
            "Weighted Error": stump["error"],
            "Alpha": stump["alpha"]
        })

    stump_df = pd.DataFrame(stump_data)

    st.dataframe(
        stump_df,
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "Alpha menunjukkan bobot kontribusi masing-masing "
        "Decision Stump dalam proses prediksi akhir."
    )
