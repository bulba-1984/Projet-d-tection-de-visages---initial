import streamlit as st
import cv2
import os
import numpy as np
from datetime import datetime

st.title("Détection de visages - Viola-Jones")

# Instructions utilisateur
st.markdown("""
1. Téléversez une image contenant des visages.
2. Choisissez la couleur du rectangle.
3. Ajustez minNeighbors et scaleFactor pour détecter plus ou moins de visages.
4. Cliquez sur 'Détecter les visages'.
""")

# Upload image
uploaded_file = st.file_uploader("Choisissez une image...", type=["jpg", "jpeg", "png"])

# Choix de la couleur
color = st.color_picker("Choisissez la couleur des rectangles", "#FF0000")

# Sliders
scaleFactor = st.slider("scaleFactor", 1.0, 2.0, 1.1, 0.01)
minNeighbors = st.slider("minNeighbors", 1, 10, 5, 1)

if uploaded_file is not None:
    # Convertir en array OpenCV
    file_bytes = np.frombuffer(uploaded_file.read(), np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    # Détection des visages
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = face_cascade.detectMultiScale(img, scaleFactor=scaleFactor, minNeighbors=minNeighbors)

    # Dessiner rectangles
    for (x, y, w, h) in faces:
        cv2.rectangle(img, (x, y), (x+w, y+h), tuple(int(color.lstrip('#')[i:i+2], 16) for i in (0, 2, 4)), 2)

    st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), channels="RGB", caption="Visages détectés")

    # Sauvegarder l'image
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"saved_images/detected_{timestamp}.png"
    cv2.imwrite(filename, img)
    st.success(f"Image enregistrée : {filename}")
