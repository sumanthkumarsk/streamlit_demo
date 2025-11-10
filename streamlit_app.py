import streamlit as st
from ultralytics import YOLO
import cv2
import tempfile

st.title("🌐 YOLOv8 Real-Time Video Stream (Cloud Mode)")

# Load YOLO model
@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")

model = load_model()

# Option 1: Upload a video file
uploaded_video = st.file_uploader("Upload a video", type=["mp4", "mov", "avi", "mkv"])

# Option 2: Use RTSP/Online camera stream
rtsp_url = st.text_input("Or enter RTSP/Online video URL (e.g., rtsp://... or http://...)")

if uploaded_video:
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(uploaded_video.read())
    video_source = tfile.name
elif rtsp_url:
    video_source = rtsp_url
else:
    st.info("Please upload a video or enter a stream URL.")
    st.stop()

cap = cv2.VideoCapture(video_source)
stframe = st.empty()

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    results = model(frame, stream=True)
    for r in results:
        frame = r.plot()

    stframe.image(frame, channels="BGR", use_container_width=True)

cap.release()
st.success("Stream ended.")
