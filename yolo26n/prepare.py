"""Validate the official YOLO26n checkpoint and export it for Jetson."""

import hashlib
import os
import shutil
import urllib.request
from pathlib import Path
from tempfile import NamedTemporaryFile


WORKSPACE = Path(__file__).resolve().parents[1]
MODEL_DIR = WORKSPACE / "downloads" / "yolo26n"
WEIGHTS = MODEL_DIR / "yolo26n.pt"
WEIGHTS_URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt"
WEIGHTS_SHA256 = "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef"
ULTRALYTICS_IMAGES = "https://ultralytics.com/images"
SKIMAGE_IMAGES = "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.25.2/skimage/data"
SAMPLES = (
    (ULTRALYTICS_IMAGES, "bus.jpg", True),
    (ULTRALYTICS_IMAGES, "zidane.jpg", True),
    (SKIMAGE_IMAGES, "astronaut.png", True),
    (SKIMAGE_IMAGES, "chelsea.png", False),
    (SKIMAGE_IMAGES, "coffee.png", False),
    (SKIMAGE_IMAGES, "motorcycle_left.png", False),
)


def download(url, destination):
    if destination.is_file():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=30) as response:
        with NamedTemporaryFile(dir=destination.parent, delete=False) as partial:
            partial_path = Path(partial.name)
            try:
                shutil.copyfileobj(response, partial)
                partial.close()
                partial_path.replace(destination)
            finally:
                partial_path.unlink(missing_ok=True)


def person_counts(model, images, backend, *, half=False):
    output = MODEL_DIR / "results" / backend
    output.mkdir(parents=True, exist_ok=True)
    counts = []
    for image in images:
        (result,) = model.predict(
            source=str(image), device="cpu", imgsz=640, rect=False, half=half,
            classes=[0], conf=0.25, verbose=False,
        )
        count = len(result.boxes)
        result.save(filename=str(output / image.name))
        print(f"{backend:8} {image.name:20} {count} person detection(s)")
        counts.append(count)
    for image, count, (_, _, has_people) in zip(images, counts, SAMPLES, strict=True):
        if bool(count) != has_people:
            raise RuntimeError(f"{backend}: {image.name} expected people={has_people}, got {count}")
    return counts


def main():
    if "YOLO_CONFIG_DIR" not in os.environ:
        config = MODEL_DIR / "ultralytics-config"
        config.mkdir(parents=True, exist_ok=True)
        os.environ["YOLO_CONFIG_DIR"] = str(config)
    download(WEIGHTS_URL, WEIGHTS)
    digest = hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
    if digest != WEIGHTS_SHA256:
        raise RuntimeError(f"Unexpected SHA-256 for {WEIGHTS}: {digest}")
    print(f"Checkpoint SHA-256: {digest}")
    import onnx
    import torch
    from ultralytics import YOLO

    # PyTorch's full-object checkpoint loader is for the official Ultralytics asset above.
    checkpoint = torch.load(WEIGHTS, map_location="cpu", weights_only=False)
    parameter_dtypes = {parameter.dtype for parameter in checkpoint["model"].parameters()}
    del checkpoint
    if parameter_dtypes != {torch.float16}:
        raise RuntimeError(f"Expected FP16 checkpoint parameters, found {parameter_dtypes}")

    images = []
    for base, filename, _ in SAMPLES:
        image = MODEL_DIR / "samples" / filename
        download(f"{base}/{filename}", image)
        images.append(image)

    model = YOLO(str(WEIGHTS), task="detect")
    if model.names[0] != "person":
        raise RuntimeError("Expected COCO person class at index 0")
    checkpoint_counts = person_counts(model, images, "pytorch")
    exported = Path(model.export(
        format="onnx", device="cpu", imgsz=640, batch=1, dynamic=False,
        opset=17, half=False, simplify=False, nms=False,
    ))
    onnx.checker.check_model(exported, full_check=True)
    onnx_counts = person_counts(YOLO(str(exported), task="detect"), images, "onnx")
    if checkpoint_counts != onnx_counts:
        raise RuntimeError(f"Person counts differ: PyTorch {checkpoint_counts}, ONNX {onnx_counts}")
    fp16_counts = person_counts(YOLO(str(WEIGHTS), task="detect"), images, "pytorch-fp16", half=True)
    if checkpoint_counts != fp16_counts:
        raise RuntimeError(f"Person counts differ: PyTorch FP32 {checkpoint_counts}, FP16 {fp16_counts}")
    print(f"Validated {exported}")


if __name__ == "__main__":
    main()
