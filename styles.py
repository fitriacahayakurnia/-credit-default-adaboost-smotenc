import streamlit as st


# =====================================================
# CUSTOM CSS - SOFT LAVENDER AESTHETIC
# =====================================================

def inject_css():
    st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

/* =====================================
   FONT DAN BACKGROUND
===================================== */

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #F8F7FC;
}

/* =====================================
   HEADER STREAMLIT
   Tetap tampil agar tombol sidebar berfungsi
===================================== */

header[data-testid="stHeader"] {
    background: #F8F7FC;
}

/* Header tetap aktif agar tombol sidebar dapat digunakan */
header[data-testid="stHeader"] {
    background: #F8F7FC;
}

/* Sembunyikan tombol Deploy saja */
[data-testid="stDeployButton"] {
    display: none !important;
}

/* Pastikan tombol pembuka sidebar tetap terlihat */
[data-testid="stSidebarCollapsedControl"] {
    display: flex !important;
    visibility: visible !important;
    opacity: 1 !important;
    pointer-events: auto !important;
}

/* Jarak konten utama */
.block-container {
    padding-top: 2rem;
}

/* =====================================
   SIDEBAR
===================================== */

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #EAE5F7 0%,
        #F2EDF9 100%
    );
    border-right: 1px solid #E2D9F1;
}

[data-testid="stSidebar"] h1 {
    color: #51416F;
    font-weight: 800;
}

[data-testid="stSidebar"] p {
    color: #766B89;
}

/* =====================================
   TYPOGRAPHY
===================================== */

h1, h2, h3 {
    color: #51416F !important;
    font-weight: 800 !important;
}

p, label, span {
    color: #625B70;
}

/* =====================================
   METRIC CARD
===================================== */

[data-testid="stMetric"] {
    background: #FFFFFF;
    padding: 20px;
    border-radius: 18px;
    border: 1px solid #ECE7F4;
    box-shadow: 0 4px 15px rgba(83, 65, 111, 0.05);
}

[data-testid="stMetricLabel"] {
    color: #81758F;
}

[data-testid="stMetricValue"] {
    color: #59477A;
    font-weight: 800;
}

/* =====================================
   BUTTON
===================================== */

.stButton > button {
    background: linear-gradient(90deg, #9B83C7, #8065B3);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 10px 24px;
    font-weight: 700;
    transition: 0.2s;
}

.stButton > button:hover {
    background: #70569F;
    color: white;
    border: none;
}

.stFormSubmitButton > button {
    background: linear-gradient(90deg, #9B83C7, #8065B3);
    color: white;
    border: none;
    border-radius: 12px;
    font-weight: 700;
}

/* =====================================
   FORM
===================================== */

div[data-testid="stForm"] {
    background: white;
    padding: 25px;
    border-radius: 20px;
    border: 1px solid #ECE7F4;
}

/* =====================================
   DATAFRAME
===================================== */

div[data-testid="stDataFrame"] {
    border-radius: 14px;
    overflow: hidden;
}

/* =====================================
   HERO SECTION
===================================== */

.hero {
    background: linear-gradient(120deg, #E9E0F7, #F8EAF2);
    padding: 30px;
    border-radius: 22px;
    margin-bottom: 25px;
    border: 1px solid #E9DFF2;
}

.hero h1 {
    color: #59477A !important;
    margin-bottom: 8px;
}

.hero p {
    color: #746681;
    font-size: 15px;
}

/* =====================================
   CARD
===================================== */

.section-card {
    background: white;
    padding: 22px;
    border-radius: 18px;
    border: 1px solid #ECE7F4;
    margin-bottom: 15px;
    color: #51416F;
}

/* =====================================
   RESULT CARD
===================================== */

.result-card {
    background: linear-gradient(135deg, #EEE8F8, #F9EDF3);
    padding: 30px;
    border-radius: 22px;
    text-align: center;
    border: 1px solid #E5D9F0;
}

/* =====================================
   SMALL TEXT
===================================== */

.small-note {
    color: #000000;
    font-size: 13px;
}

hr {
    border-color: #E8E1F0;
}

</style>
    """, unsafe_allow_html=True)
