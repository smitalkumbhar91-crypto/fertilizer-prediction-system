import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from PIL import Image

# ── Page Config ───────────────────────────────────────────────────
st.set_page_config(
    page_title="🌱 Fertilizer Prediction System",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #2e7d32;
        text-align: center;
        padding: 1rem 0;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #555;
        text-align: center;
        margin-bottom: 2rem;
    }
    .result-box {
        background: linear-gradient(135deg, #e8f5e9, #c8e6c9);
        border-left: 6px solid #2e7d32;
        border-radius: 10px;
        padding: 1.5rem;
        margin-top: 1rem;
    }
    .result-title {
        font-size: 1.3rem;
        font-weight: 600;
        color: #1b5e20;
    }
    .result-value {
        font-size: 2rem;
        font-weight: 700;
        color: #2e7d32;
    }
    .info-box {
        background: #f1f8e9;
        border-radius: 8px;
        padding: 1rem;
        margin-top: 0.5rem;
    }
    .stButton > button {
        background-color: #2e7d32;
        color: white;
        font-size: 1.1rem;
        font-weight: 600;
        border-radius: 8px;
        padding: 0.6rem 2rem;
        border: none;
        width: 100%;
    }
    .stButton > button:hover {
        background-color: #1b5e20;
    }
</style>
""", unsafe_allow_html=True)

# ── Load Model & Encoders ─────────────────────────────────────────
@st.cache_resource
def load_model():
    model   = joblib.load('fertilizer_model.pkl')
    le_soil = joblib.load('le_soil.pkl')
    le_crop = joblib.load('le_crop.pkl')
    le_fert = joblib.load('le_fert.pkl')
    return model, le_soil, le_crop, le_fert

model, le_soil, le_crop, le_fert = load_model()

# ── Fertilizer Info Dictionary ────────────────────────────────────
fert_info = {
    'Urea': {
        'desc': 'High nitrogen fertilizer (46% N). Best for leafy crops and cereals needing nitrogen boost.',
        'npk' : 'N: 46%  |  P: 0%  |  K: 0%',
        'icon': '🟡'
    },
    'DAP': {
        'desc': 'Di-Ammonium Phosphate. Excellent starter fertilizer, rich in phosphorus for root development.',
        'npk' : 'N: 18%  |  P: 46%  |  K: 0%',
        'icon': '🟤'
    },
    'MOP': {
        'desc': 'Muriate of Potash. Primary potassium source, improves crop quality and disease resistance.',
        'npk' : 'N: 0%   |  P: 0%  |  K: 60%',
        'icon': '🔴'
    },
    'NPK': {
        'desc': 'Balanced fertilizer providing all three major nutrients. Ideal for most crops and soil types.',
        'npk' : 'N: 17%  |  P: 17%  |  K: 17%',
        'icon': '🟢'
    },
    'Ammonium Sulphate': {
        'desc': 'Good nitrogen source for alkaline and acidic soils. Also provides sulphur.',
        'npk' : 'N: 21%  |  P: 0%  |  K: 0%  |  S: 24%',
        'icon': '🔵'
    },
    'SSP': {
        'desc': 'Single Super Phosphate. Provides phosphorus and sulphur. Good for oilseeds and pulses.',
        'npk' : 'N: 0%   |  P: 16%  |  K: 0%  |  S: 11%',
        'icon': '🟠'
    },
    'Compost': {
        'desc': 'Organic fertilizer that improves soil structure, water retention and microbial activity.',
        'npk' : 'N: 1-3%  |  P: 0.5-1%  |  K: 1-2%',
        'icon': '🟫'
    },
    '14-35-14': {
        'desc': 'High-phosphorus specialty fertilizer. Excellent for flowering, fruiting and root crops.',
        'npk' : 'N: 14%  |  P: 35%  |  K: 14%',
        'icon': '🟣'
    },
}

# ── Header ────────────────────────────────────────────────────────
st.markdown('<div class="main-header">🌱 Fertilizer Prediction System</div>',
            unsafe_allow_html=True)
st.markdown('<div class="sub-header">Machine Learning-Based Smart Fertilizer Recommendation for Sustainable Agriculture</div>',
            unsafe_allow_html=True)
st.divider()

# ── Sidebar ───────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/color/96/plant-under-sun.png", width=80)
    st.markdown("## 📋 About This App")
    st.info("""
    This system uses a **Random Forest** machine learning model trained on
    3,000 samples to recommend the best fertilizer based on:
    - Soil & Crop type
    - Nutrient levels (N, P, K)
    - Environmental conditions
    """)
    st.markdown("### 🧪 Model Info")
    st.success("✅ Model: Random Forest\n\n✅ Dataset: 3,000 samples\n\n✅ Features: 10\n\n✅ Classes: 8 Fertilizers")
    st.divider()
    st.markdown("### 📊 Charts")
    chart_choice = st.selectbox("View Analysis Chart",
                                ["None", "Confusion Matrix", "Feature Importance"])

# ── Main Layout ───────────────────────────────────────────────────
col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.markdown("### 🌍 Soil & Crop Information")

    soil_type = st.selectbox("🪨 Soil Type",
                             options=list(le_soil.classes_),
                             help="Select the type of soil in your field")

    crop_type = st.selectbox("🌾 Crop Type",
                             options=list(le_crop.classes_),
                             help="Select the crop you are growing")

    st.markdown("### 🌡️ Environmental Conditions")
    col_a, col_b = st.columns(2)
    with col_a:
        temperature = st.slider("🌡️ Temperature (°C)", 15.0, 45.0, 28.0, 0.5)
        humidity    = st.slider("💧 Humidity (%)",      20.0, 100.0, 60.0, 0.5)
    with col_b:
        moisture    = st.slider("🌊 Moisture (%)",      10.0, 60.0,  35.0, 0.5)
        rainfall    = st.slider("🌧️ Rainfall (mm)",    50.0, 300.0, 150.0, 1.0)

with col2:
    st.markdown("### 🧪 Soil Nutrient Levels (kg/ha)")

    nitrogen   = st.number_input("🟡 Nitrogen (N)",   min_value=0,
                                  max_value=140, value=50,
                                  help="Nitrogen content in soil (kg/ha)")
    phosphorus = st.number_input("🟠 Phosphorus (P)", min_value=0,
                                  max_value=140, value=40,
                                  help="Phosphorus content in soil (kg/ha)")
    potassium  = st.number_input("🔴 Potassium (K)",  min_value=0,
                                  max_value=200, value=60,
                                  help="Potassium content in soil (kg/ha)")
    ph         = st.slider("⚗️ Soil pH", 4.5, 8.5, 6.5, 0.1,
                            help="pH level of the soil")

    # pH indicator
    if ph < 5.5:
        st.warning("⚠️ Acidic soil — consider lime treatment")
    elif ph > 7.5:
        st.warning("⚠️ Alkaline soil — consider sulphur amendment")
    else:
        st.success("✅ Optimal pH range for most crops")

    st.markdown("###")
    predict_btn = st.button("🔍 Predict Fertilizer", use_container_width=True)

# ── Prediction ────────────────────────────────────────────────────
st.divider()

if predict_btn:
    # Encode inputs
    soil_enc = le_soil.transform([soil_type])[0]
    crop_enc = le_crop.transform([crop_type])[0]

    input_data = np.array([[soil_enc, crop_enc, temperature, humidity,
                             moisture, nitrogen, phosphorus, potassium,
                             ph, rainfall]])

    prediction_enc = model.predict(input_data)[0]
    prediction     = le_fert.inverse_transform([prediction_enc])[0]
    probabilities  = model.predict_proba(input_data)[0]
    confidence     = probabilities.max() * 100

    info = fert_info.get(prediction, {})

    # Result display
    res_col1, res_col2, res_col3 = st.columns([2, 1, 1])

    with res_col1:
        st.markdown(f"""
        <div class="result-box">
            <div class="result-title">🎯 Recommended Fertilizer</div>
            <div class="result-value">{info.get('icon','🌿')} {prediction}</div>
            <div class="info-box">
                <b>📌 Description:</b> {info.get('desc','')}<br><br>
                <b>📊 NPK Composition:</b> {info.get('npk','')}
            </div>
        </div>
        """, unsafe_allow_html=True)

    with res_col2:
        st.metric("🎯 Confidence", f"{confidence:.1f}%")
        st.metric("🪨 Soil Type",  soil_type)
        st.metric("🌾 Crop Type",  crop_type)

    with res_col3:
        st.metric("🟡 Nitrogen",   f"{nitrogen} kg/ha")
        st.metric("🟠 Phosphorus", f"{phosphorus} kg/ha")
        st.metric("🔴 Potassium",  f"{potassium} kg/ha")

    # Probability bar chart
    st.markdown("### 📊 Prediction Confidence for All Fertilizers")
    prob_df = pd.DataFrame({
        'Fertilizer' : le_fert.classes_,
        'Probability': probabilities * 100
    }).sort_values('Probability', ascending=False)

    fig, ax = plt.subplots(figsize=(10, 4))
    colors = ['#2e7d32' if f == prediction else '#a5d6a7'
              for f in prob_df['Fertilizer']]
    ax.barh(prob_df['Fertilizer'], prob_df['Probability'], color=colors)
    ax.set_xlabel('Probability (%)')
    ax.set_title('Fertilizer Recommendation Confidence')
    ax.invert_yaxis()
    for i, v in enumerate(prob_df['Probability']):
        ax.text(v + 0.3, i, f"{v:.1f}%", va='center', fontsize=9)
    plt.tight_layout()
    st.pyplot(fig)

# ── Chart Viewer ──────────────────────────────────────────────────
if chart_choice != "None":
    st.divider()
    if chart_choice == "Confusion Matrix":
        st.markdown("### 🔢 Confusion Matrix")
        st.image("confusion_matrix.png")
    elif chart_choice == "Feature Importance":
        st.markdown("### 📈 Feature Importance")
        st.image("feature_importance.png")

# ── Footer ────────────────────────────────────────────────────────
st.divider()
st.markdown("""
<div style='text-align:center; color:#888; font-size:0.85rem;'>
    🌱 Fertilizer Prediction System &nbsp;|&nbsp;
    Built with Streamlit & Scikit-learn &nbsp;|&nbsp;
    CSE Capstone Project
</div>
""", unsafe_allow_html=True)