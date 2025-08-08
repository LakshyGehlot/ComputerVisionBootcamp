import cv2
from datetime import datetime
import os

cap = cv2.VideoCapture(0)

# Set width and height of the video capture
width = 1280
height = 720
cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

last_frame = None
gap = 5
count = 0
threshold = 500
start_time = datetime.now()
save_on_motion = True
save_location = "images\\"

if save_on_motion and not os.path.exists(save_location):
    os.makedirs(save_location)

print("Capturing video...")
print("Press ESC to exit.")

while True:
    ret, frame = cap.read()

    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    delta = datetime.now() - start_time
    total_seconds = int(delta.total_seconds())

    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    seconds = total_seconds % 60

    time = "{:02d}:{:02d}:{:02d}".format(hours, minutes, seconds)
    cv2.putText(
        frame,
        time,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2,
    )

    if last_frame is not None and count >= gap:
        # Motion detection logic
        diff = cv2.absdiff(last_frame, gray)
        _, thresh = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)

        contours, _ = cv2.findContours(
            thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        motion = False
        for c in contours:
            if cv2.contourArea(c) < threshold:
                continue
            x, y, w, h = cv2.boundingRect(c)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            motion = True

        if motion:
            cv2.putText(
                frame,
                "Motion Detected!",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2,
            )
            if save_on_motion:
                time = time.replace(":", "_")
                cv2.imwrite(f"{save_location}motion_frame_{time}.jpg", frame)

        # Reset the counter and update the last_frame
        last_frame = gray.copy()
        count = 0

    if last_frame is None:
        last_frame = gray.copy()

    cv2.imshow("Motion Detection", frame)

    # Increment the counter
    count += 1

    if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
        break

cap.release()
cv2.destroyAllWindows()

print("Video capture completed.")
