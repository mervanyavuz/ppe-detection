"""
Construction-PPE Object Detection — Streamlit app
Fine-tuned YOLO11n (best.pt) · Lab Assignment 2 · Mervan Yavuz (55961)

Run locally:  pip install -r requirements.txt  &&  streamlit run app.py
"""
import io
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

MODEL_PATH = Path(__file__).parent / "best.pt"   # fine-tuned weights (NOT yolo11n.pt)

st.set_page_config(page_title="PPE Object Detection – YOLO11n", page_icon="🦺", layout="wide")


@st.cache_resource
def load_model():
    """Load the fine-tuned model once and reuse it across sessions."""
    return YOLO(str(MODEL_PATH))


def detect(model, image: Image.Image, conf: float, iou: float):
    """Run YOLO on a PIL image; return annotated RGB image, detections table and timing (ms)."""
    t0 = time.perf_counter()
    result = model.predict(image, conf=conf, iou=iou, imgsz=640, verbose=False)[0]
    ms = (time.perf_counter() - t0) * 1000
    annotated = Image.fromarray(result.plot()[..., ::-1])          # BGR -> RGB
    rows = [{"Object": model.names[int(c)], "Confidence": float(s),
             "Box (x1, y1, x2, y2)": ", ".join(str(int(v)) for v in b)}
            for b, c, s in zip(result.boxes.xyxy.cpu().numpy(),
                               result.boxes.cls.cpu().numpy(),
                               result.boxes.conf.cpu().numpy())]
    df = pd.DataFrame(rows, columns=["Object", "Confidence", "Box (x1, y1, x2, y2)"])
    return annotated, df.sort_values("Confidence", ascending=False, ignore_index=True), ms


# ---------------- UI ----------------
st.title("🦺 Construction PPE Object Detection")
st.markdown(
    "Upload a construction-site photo. A **YOLO11n model fine-tuned on the Ultralytics Construction-PPE dataset** "
    "detects workers and their safety equipment (helmet, vest, gloves, boots, goggles), missing equipment "
    "(`no_helmet`, `no_vest`, …) and forklifts, and draws bounding boxes with labels and confidence scores."
)

with st.sidebar:
    st.header("Settings")
    conf = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
    iou = st.slider("NMS IoU threshold", 0.10, 0.95, 0.45, 0.05)
    st.divider()
    st.caption("Model: YOLO11n fine-tuned → `best.pt`  \nDataset: Construction-PPE (CC BY 4.0)  \n"
               "Libraries: Ultralytics, PyTorch, Streamlit")

try:
    model = load_model()
except Exception as e:  # noqa: BLE001
    st.error(f"Could not load the model file `best.pt`: {e}")
    st.stop()

with st.sidebar:
    st.caption("Classes: " + ", ".join(model.names.values()))

uploaded = st.file_uploader("Upload an image (JPG, JPEG, PNG)", type=["jpg", "jpeg", "png"])

if uploaded is None:
    st.info("⬆️ Upload an image to start.")
    st.stop()

image = Image.open(uploaded).convert("RGB")
with st.spinner("Detecting objects…"):
    annotated, detections, ms = detect(model, image, conf, iou)

col1, col2 = st.columns(2)
with col1:
    st.subheader("Original image")
    st.image(image, width="stretch")
with col2:
    st.subheader("Detections")
    st.image(annotated, width="stretch")

m1, m2, m3 = st.columns(3)
m1.metric("Total objects detected", len(detections))
m2.metric("Distinct classes", detections["Object"].nunique() if len(detections) else 0)
m3.metric("Inference time", f"{ms:.0f} ms")

if len(detections):
    c1, c2 = st.columns([2, 1])
    with c1:
        st.subheader("Detected objects")
        st.dataframe(detections.style.format({"Confidence": "{:.2%}"}), width="stretch", hide_index=True)
    with c2:
        st.subheader("Count per class")
        st.dataframe(detections["Object"].value_counts().rename_axis("Object").reset_index(name="Count"),
                     width="stretch", hide_index=True)
else:
    st.warning("No objects detected at this confidence threshold. Try lowering it in the sidebar.")

buf = io.BytesIO()
annotated.save(buf, format="PNG")
st.download_button("⬇️ Download result image", data=buf.getvalue(),
                   file_name=f"{Path(uploaded.name).stem}_detections.png", mime="image/png")
