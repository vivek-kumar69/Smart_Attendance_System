"""Download the two pretrained ONNX models from the OpenCV model zoo.

Model files are fetched on first launch (or when missing/corrupted). Their
SHA-256 digests are checked before the downloaded files are accepted.
License notices: YuNet - MIT, SFace - Apache 2.0.
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

ZOO = "opencv/opencv_zoo/main/models"
MODELS = {
    "face_detection_yunet_2023mar.onnx": (
        [f"https://media.githubusercontent.com/media/{ZOO}/face_detection_yunet/face_detection_yunet_2023mar.onnx",
         "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
         "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx"],
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
    "face_recognition_sface_2021dec.onnx": (
        [f"https://media.githubusercontent.com/media/{ZOO}/face_recognition_sface/face_recognition_sface_2021dec.onnx",
         "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
         "https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx"],
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"),
}
DEST = Path(__file__).resolve().parent.parent / "models"


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    DEST.mkdir(exist_ok=True)
    ok = True
    for name, (urls, digest) in MODELS.items():
        path = DEST / name
        if path.exists() and sha256(path) == digest:
            print(f"OK       {name}")
            continue
        print(f"Download {name} ...")
        tmp = path.with_suffix(".part")
        for url in urls:
            try:
                urllib.request.urlretrieve(url, tmp)
            except Exception as exc:  # noqa: BLE001
                print(f"  {url}\n  failed: {exc}")
                continue
            if sha256(tmp) == digest:
                tmp.replace(path)
                print("  done (checksum verified)")
                break
            print(f"  {url}\n  checksum mismatch, trying next mirror")
        else:
            tmp.unlink(missing_ok=True)
            print(f"  Could not download {name}. Download it manually from\n  {urls[0]}\n  and put it in {DEST}")
            ok = False
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
