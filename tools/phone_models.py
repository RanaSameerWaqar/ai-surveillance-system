"""Download the ONNX detection models used by the camera monitor."""
# Verify downloaded model contents.
import hashlib
# Run external download or training commands.
import subprocess
# Resolve assets from the project root.
from surveillance.paths import MODELS

# Use the published fixed-shape model exports.
SOURCE = "https://huggingface.co/unileon-robotics/YOLO11-ONNX/resolve/main/"
# Pin each graph to the verified SHA-256 digest.
HEAD_SOURCE = ("https://huggingface.co/trysem/YOLOv8_head_detector/resolve/"
               "5f9ba067b61589b3c8120059601a016c548006b5/yolo-head-nano.onnx")
FILES = {
    "head.onnx": "899aac905efae0b504bab324a7ef3a5444612d6511966d9da1efc3964993b4c5",
    "yolo11n.onnx": "baeb4c1d6f3bb460689823cc2d40daa31e6156f2517fcd48aab0db9490d9f4e5",
    "yolo11n-pose.onnx": "84159992482a6011cea95f352180cdef6088808c11872a823e2f2a868a31d0b9",
}


# Install or verify both auxiliary networks.
def install():
    # Prepare the local model folder.
    MODELS.mkdir(exist_ok=True)
    # Check each required export independently.
    for name, expected in FILES.items():
        # Resolve its destination.
        path = MODELS / name
        # Stage downloads separately from active weights.
        source = path if path.exists() else path.with_suffix(".onnx.part")
        # Reuse existing model files.
        if not path.exists():
            # Follow the model host redirect and retry transient failures.
            subprocess.run(["curl.exe", "-fL", "--retry", "3", HEAD_SOURCE if name=="head.onnx" else SOURCE+name,
                            "-o", str(source)], check=True)
        # Validate the exact downloaded bytes.
        if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            # Stop before activating an unexpected graph.
            raise ValueError(f"Unexpected model checksum for {name}")
        # Publish newly downloaded files only.
        if source != path:
            # Promote the verified temporary file.
            source.replace(path)
        # Confirm the verified filename.
        print("Verified", name)


# Keep verification optional during imports.
if __name__ == "__main__":
    # Run the installation command.
    install()
