import streamlit as st
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


def render():

    # ==========================================================
    # TAHAP 9 - EVALUASI MODEL
    # ==========================================================

    st.markdown("---")

    st.markdown("""
    <div class="section-header">
        <h2>Tahap 9 — Evaluasi Model</h2>
        <p>Mengukur performa model Manual AdaBoost berdasarkan hasil prediksi data testing.</p>
    </div>
    """, unsafe_allow_html=True)

    if st.session_state.get("testing_complete", False):

        y_test = st.session_state["y_test"]
        y_pred = st.session_state["y_pred"]

        st.markdown("### Jalankan Evaluasi")

        if st.button(
            "Evaluasi Model",
            key="btn_evaluasi",
            use_container_width=True
        ):

            try:
                # Menghitung metrik evaluasi
                accuracy = accuracy_score(y_test, y_pred)

                precision = precision_score(
                    y_test,
                    y_pred,
                    pos_label=1,
                    zero_division=0
                )

                recall = recall_score(
                    y_test,
                    y_pred,
                    pos_label=1,
                    zero_division=0
                )

                f1 = f1_score(
                    y_test,
                    y_pred,
                    pos_label=1,
                    zero_division=0
                )

                # Classification Report
                report = classification_report(
                    y_test,
                    y_pred,
                    labels=[-1, 1],
                    target_names=[
                        "Tidak Default",
                        "Default"
                    ],
                    zero_division=0
                )

                # Confusion Matrix
                cm = confusion_matrix(
                    y_test,
                    y_pred,
                    labels=[-1, 1]
                )

                # Menyimpan hasil evaluasi
                metrics = {
                    "accuracy": accuracy,
                    "precision": precision,
                    "recall": recall,
                    "f1_score": f1
                }

                st.session_state["evaluation_metrics"] = metrics
                st.session_state["classification_report"] = report
                st.session_state["confusion_matrix"] = cm
                st.session_state["evaluation_complete"] = True

                st.success("Evaluasi model berhasil dilakukan!")

            except Exception as e:
                st.error(f"Terjadi kesalahan evaluasi: {e}")

        # MENAMPILKAN HASIL EVALUASI

        if st.session_state.get("evaluation_complete", False):

            metrics = st.session_state["evaluation_metrics"]
            cm = st.session_state["confusion_matrix"]

            st.markdown("---")
            st.markdown("### Hasil Evaluasi Model")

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

            st.markdown("### Classification Report")

            st.code(
                st.session_state["classification_report"],
                language="text"
            )

            st.markdown("## Confusion Matrix")

            cm_df = pd.DataFrame(
                cm,
                index=["Aktual: Tidak Default", "Aktual: Default"],
                columns=["Prediksi: Tidak Default", "Prediksi: Default"]
            )

            st.dataframe(
                cm_df,
                use_container_width=True
            )

            # Visualisasi confusion matrix
            import matplotlib.pyplot as plt
            import seaborn as sns

            fig, ax = plt.subplots(figsize=(7, 5))

            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Purples",
                xticklabels=["Tidak Default", "Default"],
                yticklabels=["Tidak Default", "Default"],
                ax=ax
            )

            ax.set_xlabel("Prediksi")
            ax.set_ylabel("Aktual")
            ax.set_title("Confusion Matrix - Manual AdaBoost")

            st.pyplot(fig)
            plt.close(fig)

            # Detail confusion matrix
            tn, fp, fn, tp = cm.ravel()

            st.markdown("### Detail Confusion Matrix")

            col1, col2 = st.columns(2)

            with col1:
                st.metric("True Negative (TN)", f"{tn:,}")
                st.metric("False Positive (FP)", f"{fp:,}")

            with col2:
                st.metric("False Negative (FN)", f"{fn:,}")
                st.metric("True Positive (TP)", f"{tp:,}")

            st.success(
                "Evaluasi model selesai. Hasil evaluasi siap disimpan "
                "bersama model final."
            )

    else:
        st.warning(
            "Selesaikan tahap Testing terlebih dahulu."
        )
