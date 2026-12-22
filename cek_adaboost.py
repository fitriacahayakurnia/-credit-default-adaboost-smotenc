
from src.preprocessing import run_preprocessing
from src.cross_validation import run_cross_validation
from src.adaboost_manual import ManualAdaBoost

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# 1. Preprocessing
X_train, X_test, y_train, y_test, categorical_indices = (
    run_preprocessing()
)

# 2. Membuat 4 fold
fold_results = run_cross_validation(
    X_train,
    y_train,
    categorical_indices
)

# 3. Mengambil Fold 1
fold_1 = fold_results[0]

X_fold_train = fold_1["X_train"]
y_fold_train = fold_1["y_train"]

X_fold_valid = fold_1["X_valid"]
y_fold_valid = fold_1["y_valid"]

# 4. Membuat model AdaBoost manual
model = ManualAdaBoost(n_estimators=4)

# 5. Melatih model
model.fit(X_fold_train, y_fold_train)

# 6. Prediksi data validasi
y_pred = model.predict(X_fold_valid)

# 7. Evaluasi
print("\n===== HASIL EVALUASI FOLD 1 =====")

print("Accuracy :", accuracy_score(y_fold_valid, y_pred))
print("Precision:", precision_score(
    y_fold_valid, y_pred, pos_label=1, zero_division=0
))
print("Recall   :", recall_score(
    y_fold_valid, y_pred, pos_label=1, zero_division=0
))
print("F1-Score :", f1_score(
    y_fold_valid, y_pred, pos_label=1, zero_division=0
))
