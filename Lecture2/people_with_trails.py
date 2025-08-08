import cv2
from ultralytics import YOLO
import numpy as np
from collections import defaultdict, deque

model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture("resources/walkers.mp4")

id_map = {}
nex_id = 1
trails = defaultdict(lambda: deque(maxlen=30))
appear = defaultdict(int)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    result = model.track(frame, verbose=False, persist=True, classes=[0])
    annotated_frame = frame.copy()

    if result[0].boxes and result[0].boxes.id is not None:
        boxes = result[0].boxes.xyxy.numpy().astype(int)
        ids = result[0].boxes.id.numpy().astype(int)

        for box, id in zip(boxes, ids):
            x1, y1, x2, y2 = map(int, box)
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            appear[id] += 1

            if id not in id_map and appear[id] > 10:
                id_map[id] = nex_id
                nex_id += 1

            if id in id_map:
                trails[id].append((cx, cy))
                sid = id_map[id]

                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    annotated_frame,
                    f"ID: {sid}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_DUPLEX,
                    1,
                    (5, 0, 0),
                    1,
                )
                cv2.circle(annotated_frame, (cx, cy), 5, (0, 255, 0), -1)

    cv2.imshow("YOLOv8 Tracking", annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
