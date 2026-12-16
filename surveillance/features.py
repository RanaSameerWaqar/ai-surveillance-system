# Share standard project directories.
from .paths import MODELS
# Use OpenCV image and video operations.
import cv2
# Use vectorized image and model calculations.
import numpy as np


# Share a pretrained feature extractor.
class Encoder:
    # Load weights once per encoder.
    def __init__(self):
        # Read the local MobileNetV2 graph.
        self.net = cv2.dnn.readNet(str(MODELS / "features.onnx"))

    # Embed one BGR image.
    def __call__(self, frame):
        # Scale RGB channels into the unit interval.
        rgb = cv2.resize(frame, (224, 224))[:, :, ::-1] / 255.
        # Apply ImageNet channel statistics.
        x = (rgb - [.485, .456, .406]) / [.229, .224, .225]
        # Move channels before the spatial axes.
        self.net.setInput(x.transpose(2, 0, 1)[None].astype(np.float32))
        # Flatten the single output for the linear classifier.
        return self.net.forward().flatten()


# Summarize appearance and motion together.
def temporal(sequence):
    # Combine average content with changes between neighboring frames.
    return np.concatenate([np.mean(sequence, axis=0),
                           np.abs(np.diff(sequence, axis=0)).mean(axis=0)])


# Convert a feature vector into a binary score.
def score(model, x):
    # Apply learned weights and offset.
    z = x @ model["weights"] + model["bias"]
    # Bound the sigmoid exponent to avoid overflow.
    return float(1 / (1 + np.exp(-np.clip(z, -60, 60))))
