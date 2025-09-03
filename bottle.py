import cv2 as cv
import cvzone
from ultralytics import YOLO
import math
from sort import *
import numpy as np


# Gunakan kamera laptop
cap = cv.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)
cap.set(cv.CAP_PROP_FPS, 60)

# Load model YOLO
model = YOLO('yolov8m.pt')

# Inisialisasi tracker dan garis batas
tracker = Sort(max_age=30, min_hits=2)
line = [1080, 0, 1080, 720]  
counterin = []

# Load daftar nama kelas
classnames = []
with open('classes.txt', 'r') as f:
    classnames = f.read().splitlines()

while True:
    ret, img = cap.read()
    if not ret:
        print("❌ Gagal mengambil gambar dari kamera.")
        break

    img = cv.flip(img, 1)

    detections = np.empty((0, 5))

    # Deteksi objek dengan YOLO
    results = model(img, stream=True)
    for info in results:
        parameters = info.boxes
        for box in parameters:
            x1, y1, x2, y2 = box.xyxy[0]
            confidence = box.conf[0]
            class_detect = int(box.cls[0])
            class_name = classnames[class_detect]
            conf = math.ceil(confidence * 100)

            if class_name == 'bottle' and conf >= 60:  
                x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
                current = np.array([x1, y1, x2, y2, conf])
                detections = np.vstack((detections, current))

    # Update tracker
    tracker_result = tracker.update(detections)

    # Gambar garis batas
    cv.line(img, (line[0], line[1]), (line[2], line[3]), (0, 255, 255), 5)

    for result in tracker_result:
        x1, y1, x2, y2, id = map(int, result)
        w, h = x2 - x1, y2 - y1
        cx, cy = x1 + w // 2, y1 + h // 2

        cvzone.cornerRect(img, [x1, y1, w, h], rt=5)
        cvzone.putTextRect(img, f'{id}', [x1 + 8, y1 - 12],
                           scale=2, thickness=2)

        # Cek apakah melewati garis
        if line[1] < cy < line[3] and line[0] - 15 < cx < line[0] + 15:
            cv.line(img, (line[0], line[1]), (line[2], line[3]),
                    (0, 0, 255), 10)
            if counterin.count(id) == 0:
                counterin.append(id)

    # Tampilkan total botol terdeteksi
    cvzone.putTextRect(img, f'Total Bottles = {len(counterin)}',
                       [50, 34], thickness=4, scale=2.3, border=2)

    # Tampilkan hasil
    cv.imshow('Bottle Detection', img)
    if cv.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv.destroyAllWindows()
