"""Download and verify the optional OpenCV YuNet face detector."""
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

MODEL_FILENAME = "face_detection_yunet_2023mar.onnx"
MODEL_DIR = Path.home() / ".photo-cull" / "models"
MODEL_URL = ("https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
             "models/face_detection_yunet/" + MODEL_FILENAME)
MODEL_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"


def main():
    destination = MODEL_DIR / MODEL_FILENAME
    if destination.is_file() and sha256(destination.read_bytes()).hexdigest() == MODEL_SHA256:
        print(f"已校验 {destination}")
        return
    with urlopen(MODEL_URL, timeout=25) as response:
        data = response.read(1024 * 1024)
    if sha256(data).hexdigest() != MODEL_SHA256:
        raise SystemExit("YuNet 模型 SHA-256 校验失败")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=MODEL_DIR, delete=False) as stream:
        temp = Path(stream.name)
        stream.write(data)
    try:
        temp.replace(destination)
    finally:
        temp.unlink(missing_ok=True)
    print(f"已安装 {destination}")


if __name__ == "__main__":
    main()
