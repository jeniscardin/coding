import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase
import cv2
from collections import deque

# --------------------------
# Page Config
# --------------------------
st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --------------------------
# Custom CSS
# --------------------------
st.markdown("""
    <style>
    /* Hide sidebar */
    [data-testid="stSidebar"] {
        display: none;
    }
    
    /* Main background - Clean white with subtle pattern */
    .stApp {
        background: #ffffff;
        background-image: 
            radial-gradient(circle at 20% 50%, rgba(76, 175, 80, 0.03) 0%, transparent 50%),
            radial-gradient(circle at 80% 80%, rgba(139, 195, 74, 0.03) 0%, transparent 50%);
    }
    
    /* Custom header styling */
    .main-header {
        text-align: center;
        padding: 1.5rem 1rem;
        margin-bottom: 2rem;
        position: relative;
    }
    
    .main-title {
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(135deg, #2e7d32 0%, #66bb6a 50%, #4caf50 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.3rem;
        letter-spacing: -1px;
    }
    
    .main-subtitle {
        font-size: 1rem;
        color: #616161;
        font-weight: 400;
        letter-spacing: 0.3px;
    }
    
    .subtitle-accent {
        color: #4caf50;
        font-weight: 600;
    }
    
    /* Mode selection cards */
    .mode-card {
        background: #ffffff;
        border-radius: 16px;
        padding: 2rem 1.5rem;
        margin: 0.8rem 0;
        box-shadow: 0 3px 15px rgba(0, 0, 0, 0.08);
        transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
        cursor: pointer;
        border: 2px solid #f5f5f5;
        position: relative;
        overflow: hidden;
    }
    
    .mode-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 4px;
        background: linear-gradient(90deg, #4caf50, #66bb6a);
        transform: scaleX(0);
        transition: transform 0.4s ease;
    }
    
    .mode-card:hover::before {
        transform: scaleX(1);
    }
    
    .mode-card:hover {
        transform: translateY(-8px);
        box-shadow: 0 12px 40px rgba(76, 175, 80, 0.15);
        border-color: #4caf50;
    }
    
    /* Button styling */
    .stButton > button {
        width: 100%;
        background: linear-gradient(135deg, #4caf50 0%, #66bb6a 100%);
        color: white;
        font-weight: 600;
        padding: 0.8rem 1.5rem;
        border-radius: 10px;
        border: 2px solid #43a047;
        font-size: 1rem;
        transition: all 0.3s ease;
        box-shadow: 0 2px 10px rgba(76, 175, 80, 0.2);
        letter-spacing: 0.3px;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 20px rgba(76, 175, 80, 0.35);
        background: linear-gradient(135deg, #43a047 0%, #5cb85f 100%);
        border-color: #388e3c;
    }
    
    /* Back button special styling */
    .stButton > button[kind="secondary"] {
        background: #ffffff;
        color: #424242;
        border: 2px solid #e0e0e0;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05);
    }
    
    .stButton > button[kind="secondary"]:hover {
        background: #f5f5f5;
        color: #212121;
        border-color: #bdbdbd;
    }
    
    /* Result cards */
    div[data-testid="stSuccess"] {
        background: linear-gradient(135deg, #ffffff 0%, #f1f8f4 100%);
        border: 2px solid #4caf50;
        border-radius: 12px;
        padding: 1.2rem;
        font-size: 1.1rem;
        color: #1b5e20;
        font-weight: 700;
        box-shadow: 0 4px 16px rgba(76, 175, 80, 0.12);
        position: relative;
        overflow: hidden;
    }
    
    div[data-testid="stSuccess"]::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 4px;
        background: linear-gradient(90deg, #4caf50, #66bb6a, #81c784);
    }
    
    div[data-testid="stInfo"] {
        background: linear-gradient(135deg, #ffffff 0%, #e3f2fd 100%);
        border: 2px solid #2196f3;
        border-radius: 12px;
        padding: 1.2rem;
        font-size: 1rem;
        color: #0d47a1;
        font-weight: 600;
        box-shadow: 0 4px 16px rgba(33, 150, 243, 0.12);
        position: relative;
        overflow: hidden;
    }
    
    div[data-testid="stInfo"]::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 4px;
        background: linear-gradient(90deg, #2196f3, #42a5f5, #64b5f6);
    }
    
    div[data-testid="stWarning"] {
        background: linear-gradient(135deg, #fff3e0 0%, #fffaf0 100%);
        border: 2px solid #ff9800;
        border-radius: 12px;
        padding: 1rem;
        font-size: 0.95rem;
        color: #e65100;
    }
    
    /* File uploader */
    [data-testid="stFileUploader"] {
        background: #fafafa;
        border: 2px dashed #e0e0e0;
        border-radius: 12px;
        padding: 1.5rem;
        transition: all 0.3s ease;
    }
    
    [data-testid="stFileUploader"]:hover {
        border-color: #4caf50;
        background: #f5f5f5;
    }
    
    /* Camera input */
    [data-testid="stCameraInput"] {
        background: #fafafa;
        border-radius: 12px;
        padding: 1rem;
        border: 2px solid #f5f5f5;
        max-width: 560px;
        margin: 0 auto;
    }
    
    /* Camera input video element */
    [data-testid="stCameraInput"] video {
        max-width: 100%;
        height: auto;
        max-height: 420px;
    }
    
    /* Images */
    img {
        border-radius: 12px;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.1);
        max-width: 100%;
        height: auto;
    }
    
    /* Section headers */
    h2 {
        color: #2e7d32;
        font-weight: 700;
        margin-bottom: 1.5rem;
    }
    
    /* Spinner */
    .stSpinner > div {
        border-top-color: #4caf50 !important;
    }
    
    /* Column styling */
    [data-testid="column"] {
        padding: 1rem;
    }
    
    /* Smooth transitions for everything */
    * {
        transition: background-color 0.3s ease, border-color 0.3s ease;
    }
    </style>
""", unsafe_allow_html=True)

# --------------------------
# Load Model
# --------------------------
@st.cache_resource
def load_trained_model():
    NUM_CLASSES = 15

    base_model = MobileNetV2(
        input_shape=(224,224,3),
        include_top=False,
        weights=None
    )
    base_model.trainable = False

    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation='relu'),
        layers.Dense(NUM_CLASSES, activation='softmax')
    ])

    model.load_weights("plant_disease_model.h5")
    return model

model = load_trained_model()

# --------------------------
# Class Names
# --------------------------
class_names = [
    'Pepper__bell___Bacterial_spot', 'Pepper__bell___healthy',
    'Potato___Early_blight','Potato___Late_blight','Potato___healthy',
    'Tomato_Bacterial_spot','Tomato_Early_blight','Tomato_Late_blight',
    'Tomato_Leaf_Mold','Tomato_Septoria_leaf_spot',
    'Tomato_Spider_mites_Two_spotted_spider_mite',
    'Tomato__Target_Spot','Tomato__Tomato_YellowLeaf__Curl_Virus',
    'Tomato__Tomato_mosaic_virus','Tomato_healthy'
]

# --------------------------
# Image Preprocessing
# --------------------------
def preprocess_image(img):
    img = img.resize((224,224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

# --------------------------
# Header
# --------------------------
st.markdown("""
    <div class="main-header">
        <div class="main-title">🌿 Plant Disease Detection</div>
        <div class="main-subtitle">Powered by <span class="subtitle-accent">AI Technology</span> for Healthier Plants</div>
    </div>
""", unsafe_allow_html=True)

# --------------------------
# Session State
# --------------------------
if 'selected_mode' not in st.session_state:
    st.session_state.selected_mode = None

# --------------------------
# Mode Selection
# --------------------------
if st.session_state.selected_mode is None:
    st.markdown("<br>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 1, 1], gap="large")
    
    with col1:
        st.markdown("""
            <div style='text-align: center; margin-bottom: 0.8rem;'>
                <div style='font-size: 3rem; margin-bottom: 0.8rem;'>📤</div>
                <h3 style='color: #2e7d32; margin-bottom: 0.3rem; font-size: 1.3rem;'>Upload Image</h3>
                <p style='color: #757575; font-size: 0.9rem;'>Upload a photo of the plant leaf</p>
            </div>
        """, unsafe_allow_html=True)
        if st.button("Select Upload Mode", key="btn_upload", use_container_width=True):
            st.session_state.selected_mode = "Upload Image"
            st.rerun()
    
    with col2:
        st.markdown("""
            <div style='text-align: center; margin-bottom: 0.8rem;'>
                <div style='font-size: 3rem; margin-bottom: 0.8rem;'>📷</div>
                <h3 style='color: #2e7d32; margin-bottom: 0.3rem; font-size: 1.3rem;'>Webcam Snapshot</h3>
                <p style='color: #757575; font-size: 0.9rem;'>Capture using your camera</p>
            </div>
        """, unsafe_allow_html=True)
        if st.button("Select Snapshot Mode", key="btn_snapshot", use_container_width=True):
            st.session_state.selected_mode = "Webcam Snapshot"
            st.rerun()
    
    with col3:
        st.markdown("""
            <div style='text-align: center; margin-bottom: 0.8rem;'>
                <div style='font-size: 3rem; margin-bottom: 0.8rem;'>🎥</div>
                <h3 style='color: #2e7d32; margin-bottom: 0.3rem; font-size: 1.3rem;'>Live Camera</h3>
                <p style='color: #757575; font-size: 0.9rem;'>Real-time detection</p>
            </div>
        """, unsafe_allow_html=True)
        if st.button("Select Live Mode", key="btn_live", use_container_width=True):
            st.session_state.selected_mode = "Live Camera (Real-Time)"
            st.rerun()

# --------------------------
# Upload Image Mode
# --------------------------
elif st.session_state.selected_mode == "Upload Image":
    if st.button("← Back to Modes", key="back1"):
        st.session_state.selected_mode = None
        st.rerun()
    
    st.markdown("<h2 style='text-align: center; color: #2e7d32; margin: 1.5rem 0;'>📤 Upload Leaf Image</h2>", unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader(
        "Choose a leaf image (JPG, JPEG, PNG)",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed"
    )

    if uploaded_file is not None:
        st.markdown("<br>", unsafe_allow_html=True)
        image = Image.open(uploaded_file)

        col1, col2 = st.columns([1, 1], gap="large")

        with col1:
            st.markdown("<h3 style='color: #424242; margin-bottom: 0.8rem; font-size: 1.2rem;'>📸 Your Image</h3>", unsafe_allow_html=True)
            st.image(image, use_container_width=True)

        with col2:
            st.markdown("<h3 style='color: #424242; margin-bottom: 0.8rem; font-size: 1.2rem;'>🔬 Analysis Results</h3>", unsafe_allow_html=True)
            with st.spinner('Analyzing image...'):
                img_array = preprocess_image(image)
                preds = model.predict(img_array, verbose=0)

                confidence = np.max(preds) * 100
                predicted_class = class_names[np.argmax(preds)]

                st.success(f"🌱 **Detected:** {predicted_class}")
                st.info(f"📊 **Confidence Level:** {confidence:.2f}%")

# --------------------------
# Webcam Snapshot Mode
# --------------------------
elif st.session_state.selected_mode == "Webcam Snapshot":
    if st.button("← Back to Modes", key="back2"):
        st.session_state.selected_mode = None
        st.rerun()
    
    st.markdown("<h2 style='text-align: center; color: #2e7d32; margin: 1.5rem 0;'>📷 Webcam Snapshot</h2>", unsafe_allow_html=True)

    camera_image = st.camera_input("Capture a photo of the plant leaf", label_visibility="collapsed")

    if camera_image is not None:
        st.markdown("<br>", unsafe_allow_html=True)
        image = Image.open(camera_image)

        col1, col2 = st.columns([1, 1], gap="large")

        with col1:
            st.markdown("<h3 style='color: #424242; margin-bottom: 0.8rem; font-size: 1.2rem;'>📸 Captured Image</h3>", unsafe_allow_html=True)
            st.image(image, use_container_width=True)

        with col2:
            st.markdown("<h3 style='color: #424242; margin-bottom: 0.8rem; font-size: 1.2rem;'>🔬 Analysis Results</h3>", unsafe_allow_html=True)
            with st.spinner('Analyzing image...'):
                img_array = preprocess_image(image)
                preds = model.predict(img_array, verbose=0)

                confidence = np.max(preds) * 100
                predicted_class = class_names[np.argmax(preds)]

                st.success(f"🌱 **Detected:** {predicted_class}")
                st.info(f"📊 **Confidence Level:** {confidence:.2f}%")

# --------------------------
# Live Camera Mode
# --------------------------
elif st.session_state.selected_mode == "Live Camera (Real-Time)":
    if st.button("← Back to Modes", key="back3"):
        st.session_state.selected_mode = None
        st.rerun()
    
    st.markdown("<h2 style='text-align: center; color: #2e7d32; margin: 1.5rem 0;'>🎥 Live Camera Detection</h2>", unsafe_allow_html=True)
    
    st.warning("💡 **Tips:** Hold the leaf steady, center it in frame, and ensure good lighting for best results.")

    pred_queue = deque(maxlen=5)

    class VideoTransformer(VideoTransformerBase):
        frame_count = 0

        def transform(self, frame):
            VideoTransformer.frame_count += 1

            img = frame.to_ndarray(format="bgr24")
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            # CENTER CROP
            h, w, _ = img_rgb.shape
            crop = img_rgb[
                int(h*0.2):int(h*0.8),
                int(w*0.2):int(w*0.8)
            ]

            pil_img = Image.fromarray(crop)
            img_array = preprocess_image(pil_img)

            # Predict every 5 frames
            if VideoTransformer.frame_count % 5 == 0:
                preds = model.predict(img_array, verbose=0)[0]
                pred_queue.append(preds)

            if len(pred_queue) > 0:
                avg_preds = np.mean(pred_queue, axis=0)
                confidence = np.max(avg_preds) * 100

                if confidence < 70:
                    label = "Uncertain – adjust leaf"
                else:
                    label = class_names[np.argmax(avg_preds)]
            else:
                label = "Analyzing..."
                confidence = 0

            cv2.putText(
                img,
                f"{label} ({confidence:.1f}%)",
                (10, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (76, 175, 80),
                2
            )

            return img

    webrtc_streamer(
        key="plant-disease-live",
        video_transformer_factory=VideoTransformer
    )