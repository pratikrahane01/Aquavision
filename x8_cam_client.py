import cv2
import numpy as np
import requests
import time

URL = "http://10.136.142.168:8080/detect"
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    raise RuntimeError("Could not open laptop camera.")

print("Press 'q' in the video window to quit.")
while True:
    ret, frame = cap.read()
    if not ret:
        continue

    _, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
    t0 = time.time()
    resp = requests.post(URL, data=jpeg.tobytes(), timeout=10)
    ms = (time.time() - t0) * 1000

    if resp.status_code == 200:
        out_img = cv2.imdecode(np.frombuffer(resp.content, np.uint8), cv2.IMREAD_COLOR)
        cv2.putText(out_img, f"X8 round-trip: {ms:.0f} ms", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow("Portenta X8 YOLO (Laptop Camera)", out_img)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()