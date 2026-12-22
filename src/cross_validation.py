
from sklearn.model_selection import StratifiedKFold
from imblearn.over_sampling import SMOTENC
from collections import Counter


def run_cross_validation(X_train, y_train, categorical_indices):
    """
    Membagi data training menggunakan 4-Fold Cross Validation.

    SMOTENC hanya diterapkan pada data training di setiap fold.
    Data validasi tetap menggunakan distribusi aslinya.
    """

    print("\n" + "=" * 60)
    print("PROSES 4-FOLD CROSS VALIDATION")
    print("=" * 60)

    # Membuat objek Stratified K-Fold
    skf = StratifiedKFold(
        n_splits=4,
        shuffle=True,
        random_state=42
    )

    fold_results = []

    # Membagi data menjadi 4 fold
    for fold_number, (train_index, valid_index) in enumerate(
        skf.split(X_train, y_train), start=1
    ):

        print(f"\n{'=' * 20} FOLD {fold_number} {'=' * 20}")

        # Membagi data training dan validasi
        X_fold_train = X_train.iloc[train_index].copy()
        X_fold_valid = X_train.iloc[valid_index].copy()

        y_fold_train = y_train.iloc[train_index].copy()
        y_fold_valid = y_train.iloc[valid_index].copy()

        # Distribusi kelas sebelum balancing
        print("\nDistribusi training sebelum SMOTENC:")
        print(Counter(y_fold_train))

        # SMOTENC hanya diterapkan pada training fold
        smotenc = SMOTENC(
            categorical_features=categorical_indices,
            random_state=42
        )

        X_fold_train_balanced, y_fold_train_balanced = (
            smotenc.fit_resample(
                X_fold_train,
                y_fold_train
            )
        )

        # Distribusi setelah balancing
        print("\nDistribusi training setelah SMOTENC:")
        print(Counter(y_fold_train_balanced))

        # Distribusi data validasi tetap asli
        print("\nDistribusi data validasi:")
        print(Counter(y_fold_valid))

        print("\nJumlah data:")
        print("Training sebelum balancing :", len(X_fold_train))
        print("Training setelah balancing:", len(X_fold_train_balanced))
        print("Validasi                  :", len(X_fold_valid))

        # Menyimpan hasil setiap fold
        fold_results.append({
            "fold": fold_number,
            "X_train": X_fold_train_balanced,
            "y_train": y_fold_train_balanced,
            "X_valid": X_fold_valid,
            "y_valid": y_fold_valid
        })

    print("\n" + "=" * 60)
    print("4-FOLD CROSS VALIDATION SELESAI")
    print("=" * 60)

    return fold_results
