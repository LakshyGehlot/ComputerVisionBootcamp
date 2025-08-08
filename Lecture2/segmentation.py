import cv2
from ultralytics import YOLO
import numpy as np

model = YOLO("yolov8n-seg.pt")

cap = cv2.VideoCapture("resources/street.mp4")

f = cv2.VideoWriter_fourcc(*"mp4v")
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))
out = cv2.VideoWriter("output/segmentation_output.mp4", f, fps, (width, height))

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model.track(source=frame, verbose=False, classes=[0], persist=True)

    for r in results:
        anotated_frame = frame.copy()
        if r.masks is not None and r.boxes is not None and r.boxes.id is not None:
            masks = r.masks.data.cpu().numpy()
            boxes = r.boxes.xyxy.cpu().numpy()
            ids = r.boxes.id.cpu().numpy().astype(int)

            for i, mask in enumerate(masks):
                x1, y1, x2, y2 = map(int, boxes[i])
                person_id = ids[i]

                resized_mask = cv2.resize(
                    mask.astype(np.uint8) * 255, (frame.shape[1], frame.shape[0])
                )
                contours, _ = cv2.findContours(
                    resized_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                cv2.drawContours(anotated_frame, contours, -1, (200, 22, 163), 2)

                cv2.putText(
                    anotated_frame,
                    f"ID: {person_id}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_DUPLEX,
                    1,
                    (200, 22, 163),
                    1,
                )

    cv2.imshow("YOLOv8 Segmentation", anotated_frame)
    out.write(anotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
out.release()
cv2.destroyAllWindows()
