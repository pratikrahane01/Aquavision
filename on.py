from ultralytics import YOLO

model = YOLO("best.pt")  # path to your .pt file
model.export(format="onnx", imgsz=320, simplify=True, batch=1)