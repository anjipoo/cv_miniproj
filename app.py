import streamlit as st
import cv2
import numpy as np
from inference import detect_frame

st.title("🔥 PPE + Fire Detection System")

option = st.radio("Select Input Type", ["Image", "Video", "Webcam"])

# IMAGE
if option == "Image":
    file = st.file_uploader("Upload Image")

    if file:
        img = cv2.imdecode(
            np.frombuffer(file.read(), np.uint8), 1
        )

        img = cv2.resize(img, (640, 480))

        output, alerts = detect_frame(img)

        st.image(output, channels="BGR")

        for a in alerts:
            st.error(a)

# VIDEO
elif option == "Video":
    file = st.file_uploader("Upload Video")

    if file:
        tfile = open("temp.mp4", "wb")
        tfile.write(file.read())

        cap = cv2.VideoCapture("temp.mp4")
        stframe = st.empty()

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.resize(frame, (640, 480))

            output, alerts = detect_frame(frame)

            stframe.image(output, channels="BGR")

        cap.release()

# WEBCAM
elif option == "Webcam":
    run = st.checkbox("Start Webcam")

    cap = cv2.VideoCapture(0)
    frame_placeholder = st.empty()

    while run:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (640, 480))

        output, alerts = detect_frame(frame)

        frame_placeholder.image(output, channels="BGR")

        for a in alerts:
            st.warning(a)

    cap.release()