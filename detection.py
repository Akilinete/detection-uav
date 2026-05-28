import cv2
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture("videoprueba.MP4")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, conf=0.4, verbose=False)[0]
    annotated = results.plot()

    # Cambia 1280x720 al tamaño que quieras
    resized = cv2.resize(annotated, (1280, 720))
    cv2.imshow("Detección UAV", resized)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()