"""Optional CPU acceleration for fixed input YOLO networks."""
import cv2


class Session:
    def __init__(self, path, ort, threads):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.log_severity_level = 3
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def setInput(self, tensor):
        self.tensor = tensor

    def forward(self):
        return self.session.run(None, {self.input_name: self.tensor})[0]


def camera_networks(paths, threads=2):
    try:
        import onnxruntime as ort
        return tuple(Session(path, ort, threads) for path in paths)
    except (ImportError, OSError, RuntimeError, ValueError):
        return tuple(cv2.dnn.readNet(str(path)) for path in paths)
