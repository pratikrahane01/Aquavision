Here is your documentation expanded with the specific technicalities and topics behind why the ONNX model underperformed:

## Initial Deployment & Evaluation

We exported the model to ONNX format (`best.onnx`) and deployed it in a Docker container on the Arduino Portenta X8 using `onnxruntime==1.17.3` and `opencv-python-headless`. However, when evaluated against sample images, detection performance was noticeably worse than the original `best.pt` weights running under Ultralytics.

## Root Cause Investigation

Testing the standalone ONNX model locally produced the same poor results, confirming the issue was not caused by containerization or the Arduino Portenta X8 hardware environment. Instead, the degradation stems from **preprocessing, postprocessing, and export-configuration mismatches** between Ultralytics' native PyTorch pipeline and raw ONNX Runtime inference.

### Key Technical Factors

* **Color Space Mismatch (`BGR` vs. `RGB`)**
OpenCV (`cv2.imread`) loads images in **BGR** channel order, while Ultralytics trains and runs inference on **RGB** tensors. Passing raw BGR data swaps the red and blue channels, corrupting feature extraction and lowering class confidence scores.
* **Geometric Distortion (Direct Resize vs. Letterbox Padding)**
Direct resizing (`cv2.resize`) stretches rectangular images into a square input tensor, warping object aspect ratios. Ultralytics uses **letterbox padding** (aspect-ratio-preserving scaling with `(114, 114, 114)` gray borders), and predicted coordinates must have that padding `(dw, dh)` and scale factor `r` inverted during postprocessing.
* **Tensor Layout & Normalization (`HWC uint8` → `NCHW float32`)**
Raw image arrays must be normalized to `[0.0, 1.0]` (`float32`), transposed from channel-last (`HWC`) to channel-first (`CHW`), and expanded with a batch dimension (`NCHW`, shape `(1, 3, H, W)`).
* **Input Resolution Loss (`imgsz=320` vs. `640`)**
Exporting `best.onnx` at `imgsz=320` while evaluating `best.pt` at `640x640` reduces spatial detail, causing small or distant objects to be missed or misclassified.
* **ONNX Export & Operator Compatibility (`opset` & `simplify`)**
Running graph simplification (`simplify=True` via `onnxsim`) or exporting with a newer default opset can alter or break detection head nodes under `onnxruntime==1.17.3`. Exporting with `opset=12`, `simplify=False`, and `dynamic=False` produces a safer FP32 baseline.
* **Output Tensor Decoding & NMS**
Raw ONNX outputs do not include built-in postprocessing unless exported end-to-end. Standard YOLOv8/v11/v12 detection heads output `(1, 4 + num_classes, num_anchors)`, which must be transposed, filtered by confidence threshold, and passed through **Non-Maximum Suppression (NMS)** (`cv2.dnn.NMSBoxes`) to remove overlapping boxes.

## Resolution Checklist

| Topic | Required Adjustment |
| --- | --- |
| **Export** | `yolo export model=weights/best.pt format=onnx imgsz=640 opset=12 simplify=False dynamic=False` |
| **Preprocessing** | Letterbox `(114, 114, 114)` → `cv2.COLOR_BGR2RGB` → `/ 255.0` (`float32`) → `NCHW` |
| **Postprocessing** | Undo `(dw, dh)` padding and scale `r` → apply `cv2.dnn.NMSBoxes` |
| **Parity Check** | Verify `.pt` vs. `.onnx` at identical `imgsz` and `conf` thresholds |