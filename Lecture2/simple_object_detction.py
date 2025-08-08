import cv2
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

# load image
img = cv2.imread("resources/person1.png")
# cv2.imshow("Image", img)

result = model(img)

# annotated image
annotated_image = result[0].plot()
cv2.imshow("Image", annotated_image)

cv2.waitKey(0)
cv2.destroyAllWindows()
