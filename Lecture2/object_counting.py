import cv2
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture("resources/bottles.mp4")
unique_ids = set()
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))
OUTPUT_LOCATION = "output/bottles_count.mp4"

frame_width = int(0.3 * width)
frame_height = int(0.3 * height)

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
vo_writer = cv2.VideoWriter(OUTPUT_LOCATION, fourcc, fps, (width, height))

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model.track(frame, verbose=False, classes=[39], persist=True)
    annotated_frame = results[0].plot()

    if results[0].boxes and results[0].boxes.id is not None:
        unique_ids.update(results[0].boxes.id.tolist())

    cv2.putText(
        annotated_frame,
        f"Bottle Count: {len(unique_ids)}",
        (50, 120),
        cv2.FONT_HERSHEY_SCRIPT_COMPLEX,
        6,
        (0, 255, 0),
        4,
    )

    cv2.imshow(
        "YOLOv8 Inference", cv2.resize(annotated_frame, (frame_width, frame_height))
    )

    vo_writer.write(annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
vo_writer.release()
cv2.destroyAllWindows()
