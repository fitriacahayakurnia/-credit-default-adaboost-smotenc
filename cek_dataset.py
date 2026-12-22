
import pandas as pd

# Membaca dataset CSV
df = pd.read_csv("data/UCI_Credit_Card.csv", sep=";")

print("=" * 50)
print("INFORMASI DATASET UCI CREDIT CARD")
print("=" * 50)

# Ukuran dataset
print("Jumlah baris:", df.shape[0])
print("Jumlah kolom:", df.shape[1])

# Preview dataset
print("\n5 Data Pertama:")
print(df.head())

# Nama kolom
print("\nDaftar Kolom:")
print(df.columns.tolist())

# Distribusi target
target = "default.payment.next.month"

print("\nDistribusi Target:")
print(df[target].value_counts())

# Missing value
print("\nTotal Missing Value:")
print(df.isnull().sum().sum())

print("\nPemeriksaan dataset selesai.")
