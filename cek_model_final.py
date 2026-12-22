
# ==============================================
# IMPORT LIBRARY
from pathlib import Path
import joblib
# ==============================================

from src.preprocessing import run_preprocessing
from src.balancing import balance_training_data
from src.adaboost_manual import ManualAdaBoost

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# ==============================================
# 1. PREPROCESSING
# ==============================================

print("\n" + "=" * 65)
print("TAHAP 1: PREPROCESSING DAN PEMBAGIAN DATA")
print("=" * 65)

X_train, X_test, y_train, y_test, categorical_indices = (
    run_preprocessing()
)


# ==============================================
# 2. DATA BALANCING
# ==============================================

print("\n" + "=" * 65)
print("TAHAP 2: DATA BALANCING MENGGUNAKAN SMOTENC")
print("=" * 65)

X_train_balanced, y_train_balanced = balance_training_data(
    X_train,
    y_train,
    categorical_indices
)

print("\nJumlah data training setelah balancing:",
      len(X_train_balanced))

print("Jumlah data testing:",
      len(X_test))


# ==============================================
# 3. TRAINING ADABOOST MANUAL
# ==============================================

print("\n" + "=" * 65)
print("TAHAP 3: TRAINING MODEL ADABOOST MANUAL")
print("=" * 65)

model = ManualAdaBoost(n_estimators=4)

model.fit(
    X_train_balanced,
    y_train_balanced
)

print("\nJumlah Decision Stump yang terbentuk:",
      len(model.stumps))


# ==============================================
# 4. PREDIKSI DATA TESTING
# ==============================================

print("\n" + "=" * 65)
print("TAHAP 4: PREDIKSI DATA TESTING")
print("=" * 65)

y_pred = model.predict(X_test)

print("Jumlah data yang diuji:", len(y_test))
print("Prediksi berhasil dilakukan.")


# ==============================================
# 5. EVALUASI MODEL
# ==============================================

print("\n" + "=" * 65)
print("TAHAP 5: EVALUASI MODEL FINAL")
print("=" * 65)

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

print("\n===== HASIL EVALUASI DATA TESTING =====")

print(f"Accuracy : {accuracy:.4f} ({accuracy * 100:.2f}%)")
print(f"Precision: {precision:.4f} ({precision * 100:.2f}%)")
print(f"Recall   : {recall:.4f} ({recall * 100:.2f}%)")
print(f"F1-Score : {f1:.4f} ({f1 * 100:.2f}%)")


# ==============================================
# 6. CONFUSION MATRIX
# ==============================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[-1, 1]
)

print("\n===== CONFUSION MATRIX =====")
print("Urutan label: [-1, 1]")
print(cm)

print("\nKeterangan:")
print("TN:", cm[0, 0])
print("FP:", cm[0, 1])
print("FN:", cm[1, 0])
print("TP:", cm[1, 1])


# ==============================================
# 7. CLASSIFICATION REPORT
# ==============================================

print("\n===== CLASSIFICATION REPORT =====")

print(
    classification_report(
        y_test,
        y_pred,
        labels=[-1, 1],
        target_names=[
            "Tidak Default",
            "Default"
        ],
        zero_division=0
    )
)


# ==============================================
# 8. KESIMPULAN
# ==============================================

print("\n" + "=" * 65)
print("PENGUJIAN MODEL FINAL SELESAI")
print("=" * 65)

print("Metode       : Manual AdaBoost")
print("Weak Learner : Decision Stump")
print("Iterasi      :", len(model.stumps))
print("Balancing    : SMOTENC")
print("Data Training:", len(X_train_balanced))
print("Data Testing :", len(X_test))

print("\nModel berhasil dilatih dan dievaluasi.")


# ==============================================
# 9. MENYIMPAN MODEL FINAL
# ==============================================

print("\n" + "=" * 65)
print("TAHAP 6: MENYIMPAN MODEL FINAL")
print("=" * 65)

# Membuat folder models jika belum tersedia
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Menyiapkan informasi model dan hasil evaluasi
model_artifact = {
    "model": model,
    "feature_names": list(X_train.columns),
    "metrics": {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    },
    "confusion_matrix": cm,
    "labels": [-1, 1],
    "n_estimators": len(model.stumps)
}

# Menyimpan model
MODEL_PATH = MODEL_DIR / "adaboost_final.pkl"

joblib.dump(model_artifact, MODEL_PATH)

print("Model berhasil disimpan.")
print("Lokasi:", MODEL_PATH)
print("=" * 65)

