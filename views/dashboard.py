import streamlit as st
import pandas as pd
import plotly.graph_objects as go


# =====================================================
# HALAMAN DASHBOARD
# =====================================================

def render(df, artifact, metrics, cm, feature_names):

    st.markdown("""
    <div class="hero">
        <h1>Dashboard Prediksi Risiko</h1>
        <p>
        Selamat datang! Pantau informasi dataset,
        performa model, dan hasil analisis risiko
        gagal bayar kartu kredit.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Ringkasan Dataset")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Data", f"{len(df):,}")

    with col2:
        st.metric("Jumlah Fitur", len(feature_names))

    with col3:
        st.metric("Jumlah Iterasi", artifact["n_estimators"])

    st.divider()

    st.subheader("Distribusi Target Dataset")

    target_column = "default.payment.next.month"
    target_counts = df[target_column].value_counts().sort_index()

    distribution = pd.DataFrame({
        "Status": ["Tidak Default", "Default"],
        "Jumlah": [
            target_counts.get(0, 0),
            target_counts.get(1, 0)
        ]
    })

    col1, col2 = st.columns([1.2, 1])

    with col1:
        fig_distribution = go.Figure(
            data=[
                go.Pie(
                    labels=distribution["Status"],
                    values=distribution["Jumlah"],
                    hole=0.55,
                    textinfo="label+percent",
                    marker=dict(
                        colors=["#B8A3D9", "#E7AFC7"]
                    )
                )
            ]
        )

        fig_distribution.update_layout(
            height=350,
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#625B70"),
            margin=dict(t=20, b=20, l=20, r=20)
        )

        st.plotly_chart(
            fig_distribution,
            use_container_width=True
        )

    with col2:
        st.dataframe(
            distribution,
            use_container_width=True,
            hide_index=True
        )

        st.info(
            "Distribusi ini menunjukkan kondisi dataset asli "
            "sebelum proses balancing."
        )

    st.divider()

    st.subheader("Evaluasi Model Final")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Accuracy",
            f"{metrics['accuracy'] * 100:.2f}%"
        )

    with col2:
        st.metric(
            "Precision",
            f"{metrics['precision'] * 100:.2f}%"
        )

    with col3:
        st.metric(
            "Recall",
            f"{metrics['recall'] * 100:.2f}%"
        )

    with col4:
        st.metric(
            "F1-Score",
            f"{metrics['f1_score'] * 100:.2f}%"
        )

    st.caption(
        "Evaluasi menggunakan 6.000 data testing "
        "yang tidak digunakan dalam proses training."
    )

    st.divider()

    st.subheader("Confusion Matrix")

    fig_cm = go.Figure(
    data=go.Heatmap(
        z=cm,
        x=["Prediksi Tidak Default", "Prediksi Default"],
        y=["Aktual Tidak Default", "Aktual Default"],
        text=cm,
        texttemplate="%{text}",
        textfont=dict(
            color="#51416F",
            size=16
        ),
        colorscale=[
            [0, "#F5EDF9"],
            [0.5, "#C9B6E4"],
            [1, "#8065B3"]
        ],
        showscale=True
        )
    )

    fig_cm.update_layout(
    xaxis=dict(
        title=dict(
            text="Hasil Prediksi",
            font=dict(color="#51416F")
        ),
        tickfont=dict(
            color="#51416F",
            size=13
        )
    ),
    yaxis=dict(
        title=dict(
            text="Kondisi Aktual",
            font=dict(color="#51416F")
        ),
        tickfont=dict(
            color="#51416F",
            size=13
        )
    ),
    height=430,
    paper_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#51416F")
    )

    st.plotly_chart(
        fig_cm,
        use_container_width=True
    )

    st.divider()

    st.subheader("Kesimpulan")

    st.markdown(f"""
    <div class="section-card">
        Model <b>Manual AdaBoost</b> memperoleh accuracy
        sebesar <b>{metrics['accuracy'] * 100:.2f}%</b>
        pada data testing.

        <br><br>

        Model menggunakan <b>{artifact['n_estimators']}
        Decision Stump</b> sebagai weak learner dan
        SMOTENC sebagai metode balancing data.
    </div>
    """, unsafe_allow_html=True)
