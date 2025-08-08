import cv2
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
# cap = cv2.VideoCapture(0)       # For live stream
cap = cv2.VideoCapture("resources/street.mp4")  # For video

# Save as video
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
# OUTPUT_FILE = "output/street_object_detection.mp4"
OUTPUT_FILE = "output/detct_humans_on_street.mp4"
vo_writer = cv2.VideoWriter(OUTPUT_FILE, fourcc, fps, (width, height))

while True:
    ret, frame = cap.read()
    if not ret:
        break

    result = model(frame, verbose=False, classes=[0])  # class 0 is for human
    annotated_frame = result[0].plot()

    cv2.imshow("YOLOv8 Inference", annotated_frame)

    # Write frame to video file
    vo_writer.write(annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
vo_writer.release()  # Relese video writer
cv2.destroyAllWindows()
