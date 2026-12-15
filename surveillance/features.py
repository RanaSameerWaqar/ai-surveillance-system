from .paths import MODELS
import cv2
import numpy as np


class Encoder:
    def __init__(self):
        self.net = cv2.dnn.readNet(str(MODELS / "features.onnx"))

    def __call__(self, frame):
        rgb = cv2.resize(frame, (224, 224))[:, :, ::-1] / 255.
        x = (rgb - [.485, .456, .406]) / [.229, .224, .225]
        self.net.setInput(x.transpose(2, 0, 1)[None].astype(np.float32))
        return self.net.forward().flatten()


def temporal(sequence):
    return np.concatenate([np.mean(sequence, axis=0),
                           np.abs(np.diff(sequence, axis=0)).mean(axis=0)])


def score(model, x):
    z = x @ model["weights"] + model["bias"]
    return float(1 / (1 + np.exp(-np.clip(z, -60, 60))))
