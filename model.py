# streamlit_friend_detector_cpu.py

import streamlit as st
from ultralytics import YOLO
import face_recognition
import numpy as np
import cv2
from PIL import Image
import pickle
import os


# ================== STREAMLIT UI ==================
st.set_page_config(page_title="Friend Detector ❤️", layout="wide")
st.title("🎯 Friend vs Not Friend Detector")
st.markdown("""
Upload an image and detect if your friend is present!  
This project is dedicated to my amazing friend ❤️
""")

st.sidebar.header("Settings")
confidence_threshold = st.sidebar.slider("YOLO Confidence Threshold", 0.1, 1.0, 0.3, 0.05)
draw_boxes = st.sidebar.checkbox("Draw bounding boxes", True)

# ================== LOAD MODELS ==================
@st.cache_resource
def load_yolo_model(path="yolov8n-face.pt"):
    return YOLO(path)

@st.cache_resource
def load_friend_encoding(path="friend_encoding.pkl"):
    with open(path, "rb") as f:
        return pickle.load(f)

# Load YOLO face detector
yolo_model = load_yolo_model()
friend_encoding = load_friend_encoding()

# ================== IMAGE UPLOAD ==================
uploaded_file = st.file_uploader("Upload an image", type=["jpg","jpeg","png"])

if uploaded_file and friend_encoding is not None:
    # Load image
    img = np.array(Image.open(uploaded_file).convert("RGB"))
    img_bgr = img[:,:,::-1]  # RGB -> BGR for OpenCV

    # Run YOLO detection
    results = yolo_model.predict(img_bgr, conf=confidence_threshold, verbose=False)
    result = results[0]
    detected_faces = result.boxes.xyxy  # [x1, y1, x2, y2]
    
    annotated_img = img_bgr.copy()
    friend_count = 0

    # ================== FACE RECOGNITION ==================
    for i, box in enumerate(detected_faces):
        x1, y1, x2, y2 = map(int, box)
        face_crop = img_bgr[y1:y2, x1:x2]
        face_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
        encodings = face_recognition.face_encodings(face_rgb)

        if len(encodings) == 0:
            label = "Face not clear ❌"
            color = (0, 0, 255)
        else:
            match = face_recognition.compare_faces([friend_encoding], encodings[0])
            if match[0]:
                label = "Friend ✅"
                color = (0, 255, 0)
                friend_count += 1
            else:
                label = "Not Friend ❌"
                color = (0, 0, 255)

        # Draw bounding box
        if draw_boxes:
            cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(annotated_img, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # Show results
    st.image(annotated_img[:,:,::-1], caption=f"Detected {len(detected_faces)} face(s), Friend(s): {friend_count}", use_column_width=True)
    
    if friend_count > 0:
        st.balloons()
        st.markdown("<h3 style='color: purple;'>Your friend is here! ❤️</h3>", unsafe_allow_html=True)
    else:
        st.markdown("<h3 style='color: red;'>No friend detected ❌</h3>", unsafe_allow_html=True)
