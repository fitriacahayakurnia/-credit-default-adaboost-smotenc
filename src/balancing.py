
from imblearn.over_sampling import SMOTENC
from collections import Counter


def balance_training_data(X_train, y_train, categorical_indices):
    """
    Melakukan balancing data training menggunakan SMOTENC.
    Data testing tidak diproses pada fungsi ini.
    """

    print("\n" + "=" * 55)
    print("PROSES DATA BALANCING MENGGUNAKAN SMOTENC")
    print("=" * 55)

    # Memeriksa distribusi kelas sebelum balancing
    print("\nDistribusi kelas sebelum balancing:")
    print(Counter(y_train))

    # Membuat objek SMOTENC
    smotenc = SMOTENC(
        categorical_features=categorical_indices,
        random_state=42
    )

    # Melakukan balancing hanya pada data training
    X_balanced, y_balanced = smotenc.fit_resample(
        X_train,
        y_train
    )

    # Memeriksa distribusi kelas setelah balancing
    print("\nDistribusi kelas setelah balancing:")
    print(Counter(y_balanced))

    # Menampilkan jumlah data
    print("\nJumlah data sebelum balancing:", len(X_train))
    print("Jumlah data setelah balancing:", len(X_balanced))

    print("\nBalancing data berhasil.")
    print("=" * 55)

    return X_balanced, y_balanced
