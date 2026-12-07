"""Download and verify the MediaPipe Face Landmarker model."""
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
MODEL_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"


def main():
    destination = Path(__file__).resolve().with_name("face_landmarker.task")
    if destination.exists():
        if sha256(destination.read_bytes()).hexdigest() != MODEL_SHA256:
            raise SystemExit(f"Existing file has a different checksum: {destination}")
        print(f"Model already available: {destination}")
        return

    with urlopen(MODEL_URL, timeout=45) as response:
        content = response.read()
    if sha256(content).hexdigest() != MODEL_SHA256:
        raise SystemExit("Model checksum did not match the expected release.")

    with NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
        temp = Path(stream.name)
        stream.write(content)
    try:
        if destination.exists():
            raise SystemExit(f"Model already exists: {destination}")
        temp.replace(destination)
    finally:
        temp.unlink(missing_ok=True)
    print(f"Model installed: {destination}")


if __name__ == "__main__":
    main()
