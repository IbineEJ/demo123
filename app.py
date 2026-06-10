"""
FINAL APP: Wheel Visibility Detection with trained YOLOv8 model.

Usage:
    streamlit run app.py

Requirements:
    pip install streamlit ultralytics opencv-python-headless

Make sure you have trained the model first (step3_train.py).
If no trained model found, falls back to yolov8n.pt (vehicle detection).
"""

import streamlit as st
import cv2
import tempfile
import time
import numpy as np
from pathlib import Path
from ultralytics import YOLO

# ─── Config ──────────────────────────────────────────────────────────────────
TRAINED_MODEL  = "runs/detect/wheel_train/weights/best.pt"
FALLBACK_MODEL = "yolov8n.pt"
VEHICLE_CLASSES = {2, 3, 5, 7}   # car, motorcycle, bus, truck (COCO)
TARGET_FPS     = 30
CONF_THRESHOLD = 0.35

# ─── Load model ──────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    if Path(TRAINED_MODEL).exists():
        st.sidebar.success(f"✅ Using trained wheel model")
        return YOLO(TRAINED_MODEL), "trained"
    else:
        st.sidebar.warning("⚠️ Trained model not found — using fallback (vehicle detection)")
        return YOLO(FALLBACK_MODEL), "fallback"

# ─── Visibility score logic ───────────────────────────────────────────────────
def compute_visibility(x1, y1, x2, y2, W, H, mode):
    """
    Returns (score, label) where:
      1.0 = fully visible
      0.5 = partially visible
      0.0 = not visible
    """
    if mode == "trained":
        # With trained wheel model: use edge clipping to judge partial/full
        visible_x1 = max(x1, 0)
        visible_y1 = max(y1, 0)
        visible_x2 = min(x2, W)
        visible_y2 = min(y2, H)

        visible_area = max(0, visible_x2 - visible_x1) * max(0, visible_y2 - visible_y1)
        total_area   = max(1, (x2 - x1) * (y2 - y1))
        ratio = visible_area / total_area

        if ratio >= 0.85:
            return 1.0
        elif ratio >= 0.35:
            return 0.5
        else:
            return 0.0

    else:
        # Fallback: use bottom 35% of vehicle box as wheel region
        wheel_y1 = int(y1 + 0.65 * (y2 - y1))
        wheel_y2 = y2

        visible_x1 = max(x1, 0)
        visible_y1 = max(wheel_y1, 0)
        visible_x2 = min(x2, W)
        visible_y2 = min(wheel_y2, H)

        visible_area = max(0, visible_x2 - visible_x1) * max(0, visible_y2 - visible_y1)
        total_area   = max(1, (x2 - x1) * (wheel_y2 - wheel_y1))
        edge_ratio   = visible_area / total_area

        box_area    = (x2 - x1) * (wheel_y2 - wheel_y1)
        frame_area  = W * H
        size_score  = min(1.0, (box_area / frame_area) * 10)

        score = 0.7 * edge_ratio + 0.3 * size_score
        score = round(min(1.0, max(0.0, score)) * 2) / 2  # snap to 0.0 / 0.5 / 1.0
        return score


def score_color(score):
    """BGR color for cv2"""
    if score == 1.0: return (50, 220, 50)    # green
    if score == 0.5: return (0, 200, 255)    # yellow
    return (50, 50, 220)                     # red


def draw_overlay(frame, x1, y1, x2, y2, score, wheel_y1=None):
    """Draw bounding box and score badge above it."""
    color = score_color(score)
    label = f"{score:.1f}"

    box_y1 = wheel_y1 if wheel_y1 is not None else y1
    cv2.rectangle(frame, (x1, box_y1), (x2, y2), color, 2)

    # Score badge background
    text_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
    tx, ty = x1, box_y1 - 12
    cv2.rectangle(frame,
                  (tx - 2, ty - text_size[1] - 4),
                  (tx + text_size[0] + 4, ty + 4),
                  color, -1)
    cv2.putText(frame, label, (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)


# ─── Streamlit UI ────────────────────────────────────────────────────────────
st.set_page_config(page_title="Wheel Visibility Detector", page_icon="⚙️", layout="wide")
st.title("⚙️ Wheel Visibility Detection")
st.caption("Detects wheel visibility per frame → 1.0 (full) · 0.5 (partial) · 0.0 (not visible)")

model, mode = load_model()

with st.sidebar:
    st.header("⚙️ Settings")
    conf_thresh  = st.slider("Confidence threshold", 0.1, 0.9, CONF_THRESHOLD, 0.05)
    target_fps   = st.slider("Playback FPS", 5, 60, TARGET_FPS)
    show_debug   = st.checkbox("Show detection debug info", False)

uploaded = st.file_uploader("📂 Upload video (MP4)", type=["mp4", "avi", "mov", "mkv"])

if uploaded:
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tfile.write(uploaded.read())
    tfile.flush()

    st.success("✅ Video uploaded!")

    col1, col2 = st.columns([1, 1])
    with col1:
        run_btn = st.button("▶ Run Detection", type="primary", use_container_width=True)
    with col2:
        save_output = st.checkbox("💾 Save output video", value=True)

    if run_btn:
        cap    = cv2.VideoCapture(tfile.name)
        W      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        delay  = 1.0 / target_fps

        out = None
        if save_output:
            out = cv2.VideoWriter(
                "output_wheel.mp4",
                cv2.VideoWriter_fourcc(*"mp4v"),
                target_fps, (W, H)
            )

        frame_display = st.image([])
        progress      = st.progress(0)
        stats_box     = st.empty()
        fi            = 0
        score_history = []

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            results  = model(frame, conf=conf_thresh, verbose=False)[0]
            detected = False

            for box, cls, conf_val in zip(results.boxes.xyxy,
                                          results.boxes.cls,
                                          results.boxes.conf):
                class_id = int(cls)

                # Filter: trained model detects 'wheel' (class 0), fallback detects vehicles
                if mode == "fallback" and class_id not in VEHICLE_CLASSES:
                    continue

                x1, y1, x2, y2 = map(int, box)
                detected = True

                if mode == "trained":
                    score    = compute_visibility(x1, y1, x2, y2, W, H, mode)
                    draw_overlay(frame, x1, y1, x2, y2, score)
                else:
                    wheel_y1 = int(y1 + 0.65 * (y2 - y1))
                    score    = compute_visibility(x1, y1, x2, y2, W, H, mode)
                    draw_overlay(frame, x1, y1, x2, y2, score, wheel_y1)

                score_history.append(score)

                if show_debug:
                    cv2.putText(frame,
                                f"cls:{class_id} conf:{float(conf_val):.2f}",
                                (x1, y2 + 16),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

            if not detected:
                score_history.append(0.0)
                cv2.putText(frame, "0.0", (20, 44),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (50, 50, 220), 3)

            if out:
                out.write(frame)

            frame_display.image(frame, channels="BGR", use_container_width=True)
            fi += 1
            progress.progress(min(fi / total, 1.0))

            # Live stats
            if score_history:
                avg = sum(score_history) / len(score_history)
                n_full = score_history.count(1.0)
                n_half = score_history.count(0.5)
                n_none = score_history.count(0.0)
                stats_box.markdown(
                    f"**Frame {fi}/{total}** · "
                    f"🟢 Full: {n_full} · 🟡 Partial: {n_half} · 🔴 None: {n_none} · "
                    f"Avg: `{avg:.2f}`"
                )

            time.sleep(delay)

        cap.release()
        if out:
            out.release()

        # Final summary
        st.success("🎉 Detection complete!")
        if score_history:
            avg = sum(score_history) / len(score_history)
            st.markdown(f"""
| Metric | Value |
|--------|-------|
| Total frames | {len(score_history)} |
| Fully visible (1.0) | {score_history.count(1.0)} |
| Partially visible (0.5) | {score_history.count(0.5)} |
| Not visible (0.0) | {score_history.count(0.0)} |
| **Average score** | **{avg:.3f}** |
""")

        if save_output and Path("output_wheel.mp4").exists():
            st.video("output_wheel.mp4")
            with open("output_wheel.mp4", "rb") as f:
                st.download_button("⬇️ Download output video", f,
                                   file_name="wheel_detection_output.mp4",
                                   mime="video/mp4")