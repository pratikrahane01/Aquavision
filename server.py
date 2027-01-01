import time
import onnxruntime as ort

opts = ort.SessionOptions()
opts.intra_op_num_threads = 4
opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

session = ort.InferenceSession("best.onnx", sess_options=opts, providers=["CPUExecutionProvider"])