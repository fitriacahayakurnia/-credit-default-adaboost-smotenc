import pandas as pd
import streamlit as st
from imblearn.over_sampling import SMOTENC
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from src.adaboost_manual import ManualAdaBoost


def render():

    # ==========================================================
    # TAHAP 6 - CROSS VALIDATION
    # ==========================================================

    st.markdown("---")

    st.markdown("""
    <div class="section-header">
        <h2>Tahap 6 — Cross-Validation 4-Fold</h2>
        <p>Menguji kestabilan performa model Manual AdaBoost menggunakan Stratified K-Fold.</p>
    </div>
    """, unsafe_allow_html=True)

    if st.session_state.get("split_complete", False):

        X_train = st.session_state["X_train"]
        y_train = st.session_state["y_train"]
        categorical_indices = st.session_state["categorical_indices"]

        st.markdown("### Konfigurasi Cross-Validation")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Jumlah Fold", "4")

        with col2:
            st.metric("Metode", "Stratified K-Fold")

        with col3:
            st.metric("Estimator per Fold", "4 Stump")

        st.info(
            "SMOTENC hanya diterapkan pada data training di setiap fold. "
            "Data validation tetap menggunakan distribusi aslinya."
        )

        if st.button(
            "Jalankan Cross-Validation",
            key="btn_cross_validation",
            use_container_width=True
        ):

            try:
                skf = StratifiedKFold(
                    n_splits=4,
                    shuffle=True,
                    random_state=42
                )

                results = []

                progress = st.progress(0)
                status = st.empty()

                for fold, (train_idx, val_idx) in enumerate(
                    skf.split(X_train, y_train), start=1
                ):

                    status.write(f"Sedang menjalankan Fold {fold} dari 4...")

                    # Membagi data training dan validation
                    X_fold_train = X_train.iloc[train_idx]
                    X_fold_val = X_train.iloc[val_idx]

                    y_fold_train = y_train.iloc[train_idx]
                    y_fold_val = y_train.iloc[val_idx]

                    # SMOTENC hanya pada training fold
                    smotenc = SMOTENC(
                        categorical_features=categorical_indices,
                        random_state=42
                    )

                    X_fold_balanced, y_fold_balanced = (
                        smotenc.fit_resample(
                            X_fold_train,
                            y_fold_train
                        )
                    )

                    # Training Manual AdaBoost
                    fold_model = ManualAdaBoost(n_estimators=4)
                    fold_model.fit(
                        X_fold_balanced,
                        y_fold_balanced
                    )

                    # Prediksi pada validation fold asli
                    y_pred = fold_model.predict(X_fold_val)

                    # Evaluasi
                    results.append({
                        "Fold": f"Fold {fold}",
                        "Accuracy": accuracy_score(y_fold_val, y_pred),
                        "Precision": precision_score(
                            y_fold_val, y_pred,
                            pos_label=1,
                            zero_division=0
                        ),
                        "Recall": recall_score(
                            y_fold_val, y_pred,
                            pos_label=1,
                            zero_division=0
                        ),
                        "F1-Score": f1_score(
                            y_fold_val, y_pred,
                            pos_label=1,
                            zero_division=0
                        ),
                        "Data Training": len(X_fold_balanced),
                        "Data Validation": len(X_fold_val)
                    })

                    progress.progress(fold / 4)

                status.success("Cross-Validation selesai!")

                results_df = pd.DataFrame(results)

                # Menghitung rata-rata setiap metrik
                mean_results = results_df[
                    ["Accuracy", "Precision", "Recall", "F1-Score"]
                ].mean()

                st.session_state["cv_results"] = results_df
                st.session_state["cv_mean"] = mean_results
                st.session_state["cv_complete"] = True

                st.success("Hasil Cross-Validation berhasil disimpan!")

            except Exception as e:
                st.error(f"Terjadi kesalahan Cross-Validation: {e}")

        # MENAMPILKAN HASIL CROSS-VALIDATION

        if st.session_state.get("cv_complete", False):

            results_df = st.session_state["cv_results"]
            mean_results = st.session_state["cv_mean"]

            st.markdown("---")
            st.markdown("### Hasil Evaluasi Setiap Fold")

            metric_columns = [
                "Accuracy",
                "Precision",
                "Recall",
                "F1-Score"
            ]

            display_df = results_df.copy()

            for col in metric_columns:
                display_df[col] = display_df[col].map(
                    lambda value: f"{value:.4f}"
                )

            st.dataframe(
                display_df,
                use_container_width=True,
                hide_index=True
            )

            st.markdown("### Rata-Rata Performa Model")

            col1, col2, col3, col4 = st.columns(4)

            with col1:
                st.metric(
                    "Accuracy",
                    f"{mean_results['Accuracy'] * 100:.2f}%"
                )

            with col2:
                st.metric(
                    "Precision",
                    f"{mean_results['Precision'] * 100:.2f}%"
                )

            with col3:
                st.metric(
                    "Recall",
                    f"{mean_results['Recall'] * 100:.2f}%"
                )

            with col4:
                st.metric(
                    "F1-Score",
                    f"{mean_results['F1-Score'] * 100:.2f}%"
                )

            st.markdown("### Perbandingan Performa Antar Fold")

            chart_df = results_df.set_index("Fold")[metric_columns]

            st.bar_chart(chart_df)

            st.success(
                "Cross-Validation selesai. Hasil evaluasi 4 fold "
                "siap digunakan untuk analisis performa model."
            )

    else:
        st.warning(
            "Selesaikan tahap Train-Test Split terlebih dahulu."
        )
