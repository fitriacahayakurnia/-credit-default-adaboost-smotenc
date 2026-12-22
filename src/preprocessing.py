
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


# ==========================================================
# 1. KONFIGURASI DATASET
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "UCI_Credit_Card.csv"

TARGET_COLUMN = "default.payment.next.month"

# Fitur kategorikal pada dataset UCI Credit Card
CATEGORICAL_FEATURES = [
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6"
]


# ==========================================================
# 2. MEMBACA DATASET
# ==========================================================

def load_dataset():

    print("\nMembaca dataset...")

    df = pd.read_csv(DATA_PATH, sep=";")

    print("Dataset berhasil dibaca.")
    print("Jumlah baris awal:", len(df))
    print("Jumlah kolom awal:", len(df.columns))

    return df


# ==========================================================
# 3. PEMERIKSAAN DAN PEMBERSIHAN DATA
# ==========================================================


def clean_dataset(df):
    print("\nMemeriksa dataset...")

    # Membuat salinan dataset
    df = df.copy()

    # Menghapus spasi pada nama kolom
    df.columns = df.columns.str.strip()

    # Memastikan kolom target tersedia
    if TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"Kolom target '{TARGET_COLUMN}' tidak ditemukan."
        )

    # Memeriksa missing value
    missing_total = df.isnull().sum().sum()
    print("Total missing value:", missing_total)

    if missing_total > 0:
        raise ValueError(
            "Dataset memiliki missing value. "
            "Perlu penanganan sebelum pemodelan."
        )

    # Memeriksa data duplikat
    duplicate_total = df.duplicated().sum()
    print("Jumlah data duplikat:", duplicate_total)

    # Menghapus data duplikat jika ditemukan
    if duplicate_total > 0:
        df = df.drop_duplicates().reset_index(drop=True)

    # Menghapus kolom ID
    if "ID" in df.columns:
        df = df.drop(columns=["ID"])
        print("Kolom ID berhasil dihapus.")

    # Mengubah kolom angka yang terbaca sebagai object
    numeric_columns = [
        "LIMIT_BAL",
        "BILL_AMT1", "BILL_AMT2", "BILL_AMT3",
        "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
        "PAY_AMT1", "PAY_AMT2", "PAY_AMT3",
        "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"
    ]

    for col in numeric_columns:
        # Mengubah koma desimal menjadi titik
        df[col] = df[col].astype(str).str.replace(
            ",", ".", regex=False
        )

        # Mengubah tipe data menjadi numerik
        df[col] = pd.to_numeric(df[col], errors="raise")

    print("Konversi fitur numerik berhasil.")

    return df



# ==========================================================
# 4. MEMISAHKAN FITUR DAN TARGET
# ==========================================================

def prepare_features_target(df):

    print("\nMemisahkan fitur dan target...")

    # Memastikan target hanya memiliki nilai 0 dan 1
    target_values = set(df[TARGET_COLUMN].unique())

    if not target_values.issubset({0, 1}):
        raise ValueError(
            f"Nilai target tidak sesuai: {target_values}"
        )

    # Mengubah target:
    # 0 menjadi -1
    # 1 menjadi +1
    y = df[TARGET_COLUMN].map({
        0: -1,
        1: 1
    }).astype(int)

    # Mengambil seluruh fitur selain target
    X = df.drop(columns=[TARGET_COLUMN])

    # Memeriksa tipe data setiap fitur
    print("\n===== TIPE DATA FITUR =====")
    print(X.dtypes)

    # Mencari kolom yang bukan numerik
    non_numeric_columns = X.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    print("\n===== FITUR NON-NUMERIK =====")
    print(non_numeric_columns)

    # Menampilkan contoh isi kolom non-numerik
    for col in non_numeric_columns:
        print(f"\nKolom: {col}")
        print(X[col].head(10).tolist())

    # Memastikan semua fitur kategorikal tersedia
    for col in CATEGORICAL_FEATURES:
        if col not in X.columns:
            raise ValueError(
                f"Fitur kategorikal {col} tidak ditemukan."
            )

    # Posisi fitur kategorikal untuk SMOTENC
    categorical_indices = [
        X.columns.get_loc(col)
        for col in CATEGORICAL_FEATURES
    ]

    print("Jumlah fitur:", X.shape[1])
    print("Jumlah data:", X.shape[0])
    print("Fitur kategorikal:", CATEGORICAL_FEATURES)
    print("Indeks kategorikal:", categorical_indices)

    print("\nDistribusi target setelah encoding:")
    print(y.value_counts().sort_index())

    return X, y, categorical_indices


# ==========================================================
# 5. MEMBAGI DATA TRAINING DAN TESTING
# ==========================================================

def split_dataset(X, y):

    print("\nMelakukan Stratified Train-Test Split...")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("\nPembagian data berhasil.")

    print("Jumlah data training:", len(X_train))
    print("Jumlah data testing:", len(X_test))

    print("\nDistribusi target training:")
    print(y_train.value_counts().sort_index())

    print("\nDistribusi target testing:")
    print(y_test.value_counts().sort_index())

    return X_train, X_test, y_train, y_test


# ==========================================================
# 6. MENJALANKAN SELURUH PROSES PREPROCESSING
# ==========================================================

def run_preprocessing():

    print("=" * 60)
    print("PROSES DATA PREPROCESSING")
    print("=" * 60)

    # Membaca dataset
    df = load_dataset()

    # Membersihkan dataset
    df = clean_dataset(df)

    # Memisahkan fitur dan target
    X, y, categorical_indices = prepare_features_target(df)

    # Membagi data training dan testing
    X_train, X_test, y_train, y_test = split_dataset(X, y)

    print("\n" + "=" * 60)
    print("PREPROCESSING SELESAI")
    print("=" * 60)

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        categorical_indices
    )


# ==========================================================
# 7. PENGUJIAN FILE SECARA LANGSUNG
# ==========================================================

if __name__ == "__main__":

    (
        X_train,
        X_test,
        y_train,
        y_test,
        categorical_indices
    ) = run_preprocessing()
