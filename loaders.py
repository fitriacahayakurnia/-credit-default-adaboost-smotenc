import joblib
import pandas as pd
import streamlit as st

from config import MODEL_PATH, DATA_PATH


# =====================================================
# MEMUAT MODEL DAN DATASET
# =====================================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_PATH, sep=";")
