import cv2
import numpy as np
from ultralytics import YOLO
from collections import defaultdict

# Load YOLOv8 model
model = YOLO("yolov8n.pt")  # you can use yolov8s.pt if GPU available

# Load video
video_path = "videos/match.mp4"
cap = cv2.VideoCapture(video_path)

# Tracker data
player_paths = defaultdict(list)  # store player movement (centroids)
player_colors = {}                # random color for each player

# Create heatmap canvas
ret, frame = cap.read()
if not ret:
    print("❌ Error loading video")
    exit()

height, width, _ = frame.shape
heatmap = np.zeros((height, width), np.float32)
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # reset to first frame

# Player counter
unique_players = set()

# Processing loop
while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model.track(frame, persist=True, classes=[0], verbose=False)  # class 0 = person

    if results[0].boxes.id is not None:
        ids = results[0].boxes.id.int().tolist()
        boxes = results[0].boxes.xyxy.tolist()

        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = map(int, box)
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2  # center point
            pid = ids[i]

            unique_players.add(pid)  # count unique players

            if pid not in player_colors:
                player_colors[pid] = tuple(np.random.randint(0, 255, 3).tolist())

            color = player_colors[pid]

            # Track player path
            player_paths[pid].append((cx, cy))

            # Add to heatmap
            heatmap[cy, cx] += 1

            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"ID {pid}", (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # Draw movement path
            for j in range(1, len(player_paths[pid])):
                cv2.line(frame, player_paths[pid][j - 1], player_paths[pid][j], color, 2)

    # Display player count
    cv2.putText(frame, f"Players detected: {len(unique_players)}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Sports Player Tracking", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# --- Phase 4: Generate Heatmap ---
heatmap = cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX)
heatmap = np.uint8(heatmap)
heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
overlay = cv2.addWeighted(frame, 0.5, heatmap_color, 0.5, 0)

cv2.imshow("Player Movement Heatmap", overlay)
cv2.imwrite("player_heatmap.jpg", overlay)
cv2.waitKey(0)
cap.release()
cv2.destroyAllWindows()

print(f"✅ Total unique players detected: {len(unique_players)}")
print("✅ Heatmap saved as player_heatmap.jpg")
