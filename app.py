import os
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
import plotly.graph_objects as go

# ---------------------------------------------------------
# Page Configuration & Modern Theme Styling
# ---------------------------------------------------------
st.set_page_config(
    page_title="PetVision AI | Professional Image Classifier",
    page_icon="🐾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Professional CSS
st.markdown("""
<style>
    /* Main Background & Font Styling */
    .stApp {
        background: linear-gradient(135deg, #f8fafc 0%, #e2e8f0 100%);
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Card Container Base */
    .custom-card {
        background-color: #ffffff;
        border-radius: 16px;
        padding: 24px;
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.05), 0 8px 10px -6px rgba(0, 0, 0, 0.01);
        border: 1px solid #e2e8f0;
        margin-bottom: 20px;
        transition: transform 0.2s ease;
    }
    .custom-card:hover {
        transform: translateY(-2px);
    }

    /* Result Badges */
    .badge-dog {
        background: linear-gradient(135deg, #ffedd5 0%, #fed7aa 100%);
        color: #c2410c;
        border: 1px solid #fdba74;
        padding: 10px 20px;
        border-radius: 30px;
        font-weight: 700;
        font-size: 1.25rem;
        display: inline-flex;
        align-items: center;
        gap: 8px;
    }
    
    .badge-cat {
        background: linear-gradient(135deg, #e0f2fe 0%, #bae6fd 100%);
        color: #0369a1;
        border: 1px solid #7dd3fc;
        padding: 10px 20px;
        border-radius: 30px;
        font-weight: 700;
        font-size: 1.25rem;
        display: inline-flex;
        align-items: center;
        gap: 8px;
    }

    /* Metric Subtitles */
    .stat-label {
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748b;
        font-weight: 600;
        margin-bottom: 4px;
    }
    
    .stat-value {
        font-size: 1.8rem;
        font-weight: 800;
        color: #0f172a;
    }

    /* Upload Box Polish */
    section[data-testid="stFileUploader"] {
        background-color: #ffffff;
        border-radius: 16px;
        padding: 15px;
        border: 2px dashed #cbd5e1;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Header & Branding Section
# ---------------------------------------------------------
col_header_1, col_header_2 = st.columns([3, 1])

with col_header_1:
    st.title("🐾 PetVision AI")
    st.markdown("**Enterprise-grade Computer Vision** for Cat and Dog Classification.")

with col_header_2:
    st.markdown("""
        <div style="text-align: right; padding-top: 10px;">
            <span style="background-color: #dcfce7; color: #15803d; padding: 6px 14px; border-radius: 20px; font-size: 0.85rem; font-weight: 600;">
                ● System Operational
            </span>
        </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ---------------------------------------------------------
# Model Loading Function (Cached)
# ---------------------------------------------------------
@st.cache_resource
def load_keras_model(model_path):
    try:
        model = tf.keras.models.load_model(model_path)
        return model
    except Exception as e:
        st.error(f"Failed to load model file '{model_path}': {e}")
        return None

# ---------------------------------------------------------
# Sidebar Panel Controls
# ---------------------------------------------------------
st.sidebar.markdown("### ⚙️ Engine Settings")

# Dynamic Model Selection
model_options = [f for f in ["best_model.keras", "cats_dogs_model.keras"] if os.path.exists(f)]

if not model_options:
    st.error("🚨 No model files (`.keras`) detected in current working directory.")
    st.stop()

selected_model_name = st.sidebar.selectbox("Active Inference Model", model_options)
model = load_keras_model(selected_model_name)

# Classification Sensitivity Slider
threshold = st.sidebar.slider(
    "Dog Decision Threshold", 
    min_value=0.1, 
    max_value=0.9, 
    value=0.5, 
    step=0.05, 
    help="Adjust probability decision boundary (Default = 0.5)"
)

# Audio Feedback Option
enable_audio = st.sidebar.checkbox("🔊 Enable Audio Cues", value=True)

st.sidebar.markdown("---")
st.sidebar.markdown("""
**Model Pipeline Specifications**
- **Input Resolution:** `150x150` RGB
- **Rescaling:** `1 / 255.0` Normalization
- **Classifier:** Binary Sigmoid
""")

# ---------------------------------------------------------
# Main UI - Workspace Grid
# ---------------------------------------------------------
col_input, col_output = st.columns([1, 1], gap="large")

with col_input:
    st.markdown('<div class="stat-label">Step 1: Input Source</div>', unsafe_allow_html=True)
    st.subheader("Upload Image")
    uploaded_file = st.file_uploader("Select a JPG or PNG image to evaluate", type=["jpg", "jpeg", "png"])

if uploaded_file is not None and model is not None:
    # 1. Image Preprocessing
    image = Image.open(uploaded_file)
    
    with col_input:
        st.image(image, caption="Uploaded Target", use_container_width=True)
    
    # 2. Rescale & Format Image Matrix
    img_resized = image.convert("RGB").resize((150, 150))
    img_array = np.array(img_resized, dtype=np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    # 3. Model Inference Execution
    with st.spinner("Processing image tensor through CNN..."):
        prediction = model.predict(img_array, verbose=0)
        raw_prob = float(prediction[0][0])
        
        dog_prob = raw_prob
        cat_prob = 1.0 - raw_prob
        is_dog = raw_prob >= threshold

    # 4. Display Professional Results Panel
    with col_output:
        st.markdown('<div class="stat-label">Step 2: Inference Output</div>', unsafe_allow_html=True)
        st.subheader("Analysis & Metrics")
        
        # Stat Cards Grid
        m_col1, m_col2 = st.columns(2)
        
        with m_col1:
            st.markdown('<div class="custom-card">', unsafe_allow_html=True)
            st.markdown('<div class="stat-label">Predicted Class</div>', unsafe_allow_html=True)
            if is_dog:
                st.markdown('<div class="badge-dog">🐶 Dog</div>', unsafe_allow_html=True)
                if enable_audio:
                    st.audio("https://www.soundjay.com/nature/dog-bark-1.mp3", autoplay=True)
            else:
                st.markdown('<div class="badge-cat">🐱 Cat</div>', unsafe_allow_html=True)
                if enable_audio:
                    st.audio("https://www.soundjay.com/nature/cat-meow-1.mp3", autoplay=True)
            st.markdown('</div>', unsafe_allow_html=True)
            
        with m_col2:
            st.markdown('<div class="custom-card">', unsafe_allow_html=True)
            st.markdown('<div class="stat-label">Top Confidence</div>', unsafe_allow_html=True)
            top_confidence = dog_prob if is_dog else cat_prob
            st.markdown(f'<div class="stat-value">{top_confidence * 100:.1f}%</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

        # Tabbed Analytical Displays
        tab_chart, tab_data = st.tabs(["📊 Class Distribution", "🔬 Technical Inspection"])

        with tab_chart:
            # Donut Chart using Plotly
            fig = go.Figure(data=[go.Pie(
                labels=['Cat 🐱', 'Dog 🐶'],
                values=[cat_prob, dog_prob],
                hole=.65,
                marker_colors=['#38bdf8', '#fb923c'],
                textinfo='label+percent',
                hoverinfo='label+value'
            )])
            fig.update_layout(
                showlegend=False,
                margin=dict(t=10, b=10, l=10, r=10),
                height=220,
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)'
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Linear Confidence Indicators
            st.markdown("**Probability breakdown:**")
            st.write(f"Cat Probability: `{cat_prob * 100:.2f}%`")
            st.progress(float(cat_prob))
            
            st.write(f"Dog Probability: `{dog_prob * 100:.2f}%`")
            st.progress(float(dog_prob))

        with tab_data:
            st.json({
                "Engine Version": "Keras 3.x",
                "Selected Model File": selected_model_name,
                "Raw Sigmoid Activation Value": round(raw_prob, 6),
                "Decision Threshold Boundary": threshold,
                "Cat Confidence Score": f"{cat_prob * 100:.4f}%",
                "Dog Confidence Score": f"{dog_prob * 100:.4f}%",
                "Tensor Dimensions": list(img_array.shape)
            })

else:
    with col_output:
        st.markdown('<div class="custom-card" style="text-align: center; padding: 40px 20px;">', unsafe_allow_html=True)
        st.image("https://img.icons8.com/illustrations/120/000000/upload.png", width=100)
        st.markdown("#### Ready for Analysis")
        st.write("Upload an image on the left panel to begin image processing and class detection.")
        st.markdown('</div>', unsafe_allow_html=True)