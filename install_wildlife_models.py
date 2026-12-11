"""Install the upstream ONNX weights for local bird and wildlife analysis."""
import argparse
import hashlib
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
from zipfile import ZipFile

from photo_cull.wildlife_focus import MODEL_DIR, MODEL_FILES


_SUPERPICKY = (
    "https://huggingface.co/jamesphotography/SuperPicky-models/resolve/"
    "66b5a598de33724de5093f26ce7a759bb9eba482/"
)
_ANIMAL = ("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
           "rtmpose-m_simcc-ap10k_pt-aic-coco_210e-256x256-7a041aa1_20230206.zip")
_MODELS = {
    "bird_pose": (_SUPERPICKY + MODEL_FILES["bird_pose"],
                  "2b62d30e36357b807a909fb22ae55323f768feb2957fbf4ecbd840bd7525f514"),
    "bird_detector": (_SUPERPICKY + MODEL_FILES["bird_detector"],
                      "ad58b74ebe00b0cf2cde17d34d10fb97d7d7cee6b0440485c4b4ecbba16e137c"),
    "animal_pose": (_ANIMAL, "1cfd1c86e0d9e5d5f95178bcd95ee9a4e8386a624cd3c57519f27ff58cac7f28"),
}


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def install_models(names):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for name in names:
        url, expected = _MODELS[name]
        destination = MODEL_DIR / MODEL_FILES[name]
        if destination.is_file() and file_hash(destination) == expected:
            print(f"已校验 {destination.name}")
            continue
        print(f"正在下载 {destination.name} …", flush=True)
        with TemporaryDirectory(dir=MODEL_DIR) as work:
            download = Path(work) / "download"
            request = Request(url, headers={"User-Agent": "photo-cull-model-installer/1.0"})
            with urlopen(request, timeout=35) as response, download.open("wb") as target:
                shutil.copyfileobj(response, target)
            model = download
            if name == "animal_pose":
                model = download.with_suffix(".onnx")
                with ZipFile(download) as archive:
                    member, = (entry for entry in archive.namelist() if entry.endswith("/end2end.onnx"))
                    with archive.open(member) as source, model.open("wb") as target:
                        shutil.copyfileobj(source, target)
            if file_hash(model) != expected:
                raise ValueError(f"SHA-256 校验失败，未安装 {destination.name}")
            model.replace(destination)
        print(f"已安装 {destination.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bird-only", action="store_true", help="只安装鸟类定位和鸟眼模型")
    args = parser.parse_args()
    install_models(("bird_pose", "bird_detector") if args.bird_only else _MODELS)
