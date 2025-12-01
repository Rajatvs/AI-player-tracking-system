import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO
from collections import defaultdict
import tempfile
import os

st.set_page_config(page_title="Sports Player Tracker", layout="wide")

st.title("⚽ Sports Player Tracking System")
st.markdown("Upload a short sports video to detect, track, and analyze player movements.")

uploaded_file = st.file_uploader("📤 Upload a match video", type=["mp4", "avi", "mov"])

if uploaded_file is not None:
    # Save uploaded video temporarily
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(uploaded_file.read())

    st.video(tfile.name)

    run = st.button("🚀 Run Tracking")

    if run:
        st.write("Processing... please wait ⏳")

        # Load YOLO model
        model = YOLO("yolov8n.pt")

        cap = cv2.VideoCapture(tfile.name)
        player_paths = defaultdict(list)
        player_colors = {}
        ret, frame = cap.read()
        height, width, _ = frame.shape
        heatmap = np.zeros((height, width), np.float32)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        unique_players = set()

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            results = model.track(frame, persist=True, classes=[0], verbose=False)
            if results[0].boxes.id is not None:
                ids = results[0].boxes.id.int().tolist()
                boxes = results[0].boxes.xyxy.tolist()

                for i, box in enumerate(boxes):
                    x1, y1, x2, y2 = map(int, box)
                    cx, cy = (x1 + x2)//2, (y1 + y2)//2
                    pid = ids[i]
                    unique_players.add(pid)

                    if pid not in player_colors:
                        player_colors[pid] = tuple(np.random.randint(0, 255, 3).tolist())

                    color = player_colors[pid]
                    player_paths[pid].append((cx, cy))
                    heatmap[cy, cx] += 1

                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, f"ID {pid}", (x1, y1-5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                    for j in range(1, len(player_paths[pid])):
                        cv2.line(frame, player_paths[pid][j-1], player_paths[pid][j], color, 2)

            # Display player count
            cv2.putText(frame, f"Players: {len(unique_players)}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cap.release()

        # --- Generate Heatmap ---
        heatmap = cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX)
        heatmap = np.uint8(heatmap)
        heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(frame, 0.5, heatmap_color, 0.5, 0)
        heatmap_path = "player_heatmap.jpg"
        cv2.imwrite(heatmap_path, overlay)

        st.image(heatmap_path, caption="Player Movement Heatmap", use_column_width=True)
        st.success(f"✅ Total unique players detected: {len(unique_players)}")

        os.remove(tfile.name)
