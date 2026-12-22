
from src.preprocessing import run_preprocessing
from src.balancing import balance_training_data


# 1. Menjalankan preprocessing
X_train, X_test, y_train, y_test, categorical_indices = (
    run_preprocessing()
)

# 2. Melakukan balancing pada data training
X_balanced, y_balanced = balance_training_data(
    X_train,
    y_train,
    categorical_indices
)

# 3. Menampilkan hasil akhir
print("\n===== HASIL AKHIR =====")
print("Data training awal :", X_train.shape)
print("Data training setelah SMOTENC :", X_balanced.shape)
print("Data testing :", X_test.shape)
