import time
import cv2
import requests

URL = "http://127.0.0.1:8080/detect"
session = requests.Session()
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

while True:
    t0 = time.time()
    ret, frame = cap.read()
    if not ret:
        break

    # Resize down before encoding to cut USB transfer + X8 decode time
    small = cv2.resize(frame, (640, 360))
    ok, jpeg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 60])
    if not ok:
        continue

    resp = session.post(URL, data=jpeg.tobytes(), timeout=10)
    data = resp.json()

    # Scale boxes back up if drawing on the original `frame`
    sx, sy = frame.shape[1] / small.shape[1], frame.shape[0] / small.shape[0]
    for d in data.get("detections", []):
        x, y, w, h = d["box"]
        x, y, w, h = int(x * sx), int(y * sy), int(w * sx), int(h * sy)
        label = f"cls {d['class_id']} {d['conf']:.2f}"
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(frame, label, (x, max(y - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    fps = 1.0 / max(time.time() - t0, 1e-6)
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.imshow("Portenta X8 YOLO (Laptop Camera)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()