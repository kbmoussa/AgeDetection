import streamlit as st
import cv2
import numpy as np
from PIL import Image
from face_detector import FaceDetector
from predictor import AgePredictor

st.title("🧠 Détection d'âge (CNN Adience)")

uploaded = st.file_uploader("Upload une image", type=["jpg","png","jpeg"])

if uploaded:
    image = Image.open(uploaded)
    image = np.array(image)

    detector = FaceDetector()
    predictor = AgePredictor()

    faces = detector.detect(image)

    for (x1,y1,x2,y2) in faces:
        face = image[y1:y2, x1:x2]

        age, conf, probs = predictor.predict(face)

        cv2.rectangle(image,(x1,y1),(x2,y2),(0,255,0),2)
        cv2.putText(image,f"{age} ({conf:.2f})",(x1,y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,255,0),2)

        st.subheader("Probabilités")
        st.bar_chart(probs)

    st.image(image, channels="RGB")