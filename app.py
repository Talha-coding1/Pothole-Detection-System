import streamlit as st
import cv2
import numpy as np
import tempfile
import os
from PIL import Image
from model_utils import load_model, predict_pil, predict_video_frame

st.set_page_config(page_title="Pothole Detector", page_icon="🕳️", layout="wide")
st.title("🕳️ Pothole Detection System")
st.caption("YOLOv8-powered real-time pothole detection")

with st.sidebar:
    st.header("⚙️ Settings")
    weights_path = st.text_input("Model path", value="best.pt")
    conf_thresh   = st.slider("Confidence threshold", 0.1, 0.95, 0.25, 0.05)
    input_type    = st.radio("Input type", ["Image", "Video"])
    st.markdown("---")
    st.info("")

if not os.path.exists(weights_path):
    st.error(f"`{weights_path}` not found. Add your trained model file.")
    st.stop()

if input_type == "Image":
    uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if uploaded:
        pil_img = Image.open(uploaded)
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Original")
            st.image(pil_img, use_column_width=True)
        with st.spinner("Running detection…"):
            annotated, detections = predict_pil(pil_img, weights_path, conf_thresh)
        with col2:
            st.subheader(f"Detected — {len(detections)} pothole(s)")
            st.image(annotated, use_column_width=True)
        if detections:
            st.subheader("Detection Details")
            for i, d in enumerate(detections, 1):
                x1, y1, x2, y2 = d["bbox"]
                st.write(f"**#{i}** | Confidence: `{d['confidence']}` | Box: `[{x1}, {y1}, {x2}, {y2}]`")
        else:
            st.success("No potholes detected.")

else:
    uploaded = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"])
    if uploaded:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(uploaded.read())
        tfile.close()
        cap         = cv2.VideoCapture(tfile.name)
        fps         = int(cap.get(cv2.CAP_PROP_FPS)) or 25
        total       = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width       = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out_path    = tempfile.mktemp(suffix="_out.mp4")
        writer      = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        model       = load_model(weights_path)
        progress    = st.progress(0, text="Processing video…")
        stframe     = st.empty()
        frame_idx   = 0
        total_det   = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            annotated, n_det = predict_video_frame(frame, model, conf_thresh)
            total_det += n_det
            writer.write(annotated)
            if frame_idx % 10 == 0:
                stframe.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), channels="RGB", use_column_width=True)
                progress.progress(min(frame_idx / max(total, 1), 1.0), text=f"Frame {frame_idx}/{total}")
            frame_idx += 1
        cap.release()
        writer.release()
        progress.empty()
        stframe.empty()
        st.success(f"Done — {frame_idx} frames processed | {total_det} total detections")
        with open(out_path, "rb") as f:
            st.download_button("⬇️ Download annotated video", f, file_name="pothole_output.mp4", mime="video/mp4")
        os.unlink(tfile.name)
        os.unlink(out_path)
