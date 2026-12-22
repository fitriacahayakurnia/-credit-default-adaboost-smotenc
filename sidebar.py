import streamlit as st


# =====================================================
# SIDEBAR
# =====================================================

def render_sidebar():
    st.sidebar.markdown("# 💜 AdaBoost")
    st.sidebar.caption("Credit Card Risk Prediction")
    
    st.sidebar.markdown("---")
    
    menu = st.sidebar.radio(
        "MENU NAVIGASI",
        [
            "Dashboard",
            "Alur Proses Modeling",
            "Informasi Model"
        ]
    )
    
    st.sidebar.markdown("---")
    
    st.sidebar.markdown("""
<div class="section-card">
    <b>✨ Model Information</b>
    <p class="small-note">
    Algoritma: Manual AdaBoost<br>
    Weak Learner: Decision Stump<br>
    Balancing: SMOTENC<br>
    Iterasi: 4
    </p>
</div>
""", unsafe_allow_html=True)
    
    st.sidebar.caption("Made with 💜 | Credit Risk Analysis")

    return menu
