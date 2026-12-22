
from src.preprocessing import run_preprocessing
from src.cross_validation import run_cross_validation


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

# 3. Memeriksa hasil setiap fold
print("\n===== RINGKASAN CROSS VALIDATION =====")

for result in fold_results:
    print(f"\nFold {result['fold']}")
    print("Training :", result["X_train"].shape)
    print("Validasi :", result["X_valid"].shape)

print("\nJumlah fold:", len(fold_results))
print("Cross Validation berhasil dijalankan.")
