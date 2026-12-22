from pathlib import Path

# =====================================================
# KONFIGURASI PATH
# =====================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "adaboost_final.pkl"
DATA_PATH = BASE_DIR / "data" / "UCI_Credit_Card.csv"
