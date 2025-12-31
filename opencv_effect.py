import streamlit as st
import cv2
import datetime
import numpy as np

st.set_page_config(page_title="WebCam Filters", layout="centered")
st.title("Камера с фильтрами (OpenCV + Streamlit)")


filter_type = st.selectbox(
    "Выберите фильтр",
    ("Оригинал", "Ч/Б", "Размытие", "Контур")
)

record = st.checkbox("Запись видео")
stop = st.button("Остановить")

frame_window = st.image([])


cap = cv2.VideoCapture(0)

if not cap.isOpened():
    st.error("Камера не найдена")
    st.stop()

fps = cap.get(cv2.CAP_PROP_FPS)
if fps == 0:
    fps = 30.0

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = None


while cap.isOpened() and not stop:
    ret, frame = cap.read()
    if not ret:
        break

    # Timestamp
    text = datetime.datetime.now().strftime('%d-%m-%Y %H:%M:%S')
    cv2.putText(frame, text, (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1,
                (0, 255, 255), 2)

    # Filters
    if filter_type == "Ч/Б":
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    elif filter_type == "Размытие":
        frame = cv2.GaussianBlur(frame, (9, 9), 0)

    elif filter_type == "Контур":
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 100)
        frame = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

    # Record
    if record:
        if out is None:
            filename = f"video_{datetime.datetime.now().strftime('%H%M%S')}.mp4"
            out = cv2.VideoWriter(filename, fourcc, fps, (width, height))
        out.write(frame)
    else:
        if out:
            out.release()
            out = None

    # Show in Streamlit (BGR → RGB)
    frame_window.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

cap.release()
if out:
    out.release()
