
import pandas as pd

from src.preprocessing import run_preprocessing
from src.cross_validation import run_cross_validation
from src.adaboost_manual import ManualAdaBoost

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# 1. Menjalankan preprocessing
X_train, X_test, y_train, y_test, categorical_indices = (
    run_preprocessing()
)

# 2. Menjalankan 4-Fold Cross Validation
fold_results = run_cross_validation(
    X_train,
    y_train,
    categorical_indices
)

# 3. Menyimpan hasil evaluasi
evaluation_results = []

# 4. Training dan evaluasi setiap fold
for fold in fold_results:

    fold_number = fold["fold"]

    print(f"\n===== TRAINING FOLD {fold_number} =====")

    model = ManualAdaBoost(n_estimators=4)

    model.fit(
        fold["X_train"],
        fold["y_train"]
    )

    y_pred = model.predict(fold["X_valid"])
    y_true = fold["y_valid"]

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true, y_pred,
        pos_label=1,
        zero_division=0
    )

    recall = recall_score(
        y_true, y_pred,
        pos_label=1,
        zero_division=0
    )

    f1 = f1_score(
        y_true, y_pred,
        pos_label=1,
        zero_division=0
    )

    evaluation_results.append({
        "Fold": fold_number,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1
    })

# 5. Membuat tabel hasil evaluasi
results_df = pd.DataFrame(evaluation_results)

print("\n===== HASIL EVALUASI 4-FOLD =====")
print(results_df.to_string(index=False))

# 6. Menghitung rata-rata setiap metrik
print("\n===== RATA-RATA HASIL CROSS VALIDATION =====")

average_results = results_df[
    ["Accuracy", "Precision", "Recall", "F1-Score"]
].mean()

print(average_results)

print("\nCross Validation selesai.")
