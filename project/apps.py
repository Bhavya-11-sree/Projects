# app.py
import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# ===============================
# CONFIG
# ===============================
st.set_page_config(page_title="Wildlife Image Analytics", layout="wide")
IMG_SIZE = 128
CLASS_NAMES = ["Bear", "Chinkara", "Elephant", "Lion", "Peacock"]
MODEL_PATH = "wildlife_model (1).h5"

# ===============================
# Load Model (cached for performance)
# ===============================
@st.cache_resource
def load_cnn_model():
    model = load_model(MODEL_PATH)
    return model

model = load_cnn_model()

# ===============================
# Helper Functions
# ===============================
def preprocess_image(img):
    img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img_norm = img_resized.astype("float32") / 255.0
    return img_norm

def get_prediction(img):
    processed = preprocess_image(img)
    pred = model.predict(np.expand_dims(processed, axis=0), verbose=0)
    class_idx = np.argmax(pred)
    return CLASS_NAMES[class_idx], float(pred[0][class_idx])

def plot_color_histogram(image):
    chans = cv2.split(image)
    colors = ("b", "g", "r")
    plt.figure(figsize=(4,3))
    plt.title("Color Histogram")
    for (chan, color) in zip(chans, colors):
        hist = cv2.calcHist([chan], [0], None, [256], [0, 256])
        plt.plot(hist, color=color)
    plt.xlim([0, 256])
    st.pyplot(plt.gcf())
    plt.close()

# -------------------------------
# Image Enhancement Functions
# -------------------------------
def sharpen_image(img):
    kernel = np.array([[0,-1,0], [-1,5,-1], [0,-1,0]])
    return cv2.filter2D(img, -1, kernel)

def smooth_image(img):
    return cv2.GaussianBlur(img, (5,5), 0)

def hist_equalization(img):
    if len(img.shape) == 2:
        return cv2.equalizeHist(img)
    else:
        ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        ycrcb[:,:,0] = cv2.equalizeHist(ycrcb[:,:,0])
        return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)

# -------------------------------
# Edge & Frequency Functions
# -------------------------------
def sobel_edges(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    grad_x = cv2.Sobel(gray, cv2.CV_64F,1,0,ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_64F,0,1,ksize=3)
    abs_grad = cv2.convertScaleAbs(grad_x + grad_y)
    return abs_grad

def laplacian_edges(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    lap = cv2.convertScaleAbs(lap)
    return lap

def fourier_spectrum(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    magnitude_spectrum = 20*np.log(np.abs(fshift)+1)
    magnitude_spectrum = np.asarray(magnitude_spectrum, dtype=np.uint8)
    return magnitude_spectrum

# -------------------------------
# Color Analysis
# -------------------------------
def dominant_colors(img, k=3):
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pixels = img_rgb.reshape(-1,3)
    kmeans = KMeans(n_clusters=k, random_state=42).fit(pixels)
    colors = kmeans.cluster_centers_.astype(int)
    return colors

def plot_dominant_colors(colors):
    plt.figure(figsize=(4,2))
    plt.title("Dominant Colors")
    for i, color in enumerate(colors):
        plt.fill_between([i*100,(i+1)*100],[0,0],[1,1],color=np.array(color)/255)
    plt.axis('off')
    st.pyplot(plt.gcf())
    plt.close()

# ===============================
# Streamlit UI
# ===============================
st.title("🦁 Wildlife Image Analytics - Pro Edition")
st.markdown("""
Welcome to **Wildlife Image Analytics**!  
Upload an image of wildlife, and the app will:
- Predict the species["Bear", "Chinkara", "Elephant", "Lion", "Peacock"] using a MobileNetV2  model
- Analyze colors and dominant hues
- Perform image enhancements
- Detect edges and visualize frequency spectrum  

This tool is designed for **researchers, wildlife enthusiasts, and photographers** to quickly explore wildlife images.
""")

uploaded_file = st.file_uploader("📂 Upload a wildlife image", type=["jpg","jpeg","png"])

if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)

    # ===== Prediction First =====
    st.subheader("🧠 Species Prediction")
    label, prob = get_prediction(img)
    st.success(f"Predicted: **{label}** with confidence **{prob*100:.2f}%**")

    # ===== Original Image =====
    st.subheader("📷 Original Image")
    st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), use_column_width=True)

    # ===== Expandable Sections =====
    with st.expander("✨ Image Enhancements"):
        st.image(sharpen_image(img), caption="Sharpened", use_column_width=True)
        st.image(smooth_image(img), caption="Smoothed (Gaussian Blur)", use_column_width=True)
        st.image(hist_equalization(img), caption="Histogram Equalization", use_column_width=True)

    with st.expander("🌊 Edge Detection"):
        st.image(sobel_edges(img), caption="Sobel Edges", use_column_width=True, channels="GRAY")
        st.image(laplacian_edges(img), caption="Laplacian Edges", use_column_width=True, channels="GRAY")

    with st.expander("🌐 Frequency Analysis"):
        st.image(fourier_spectrum(img), caption="Fourier Spectrum", use_column_width=True, channels="GRAY")

    with st.expander("📊 Color Analysis"):
        plot_color_histogram(img)
        colors = dominant_colors(img, k=5)
        plot_dominant_colors(colors)




