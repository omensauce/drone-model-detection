"""Collect Tello JPEGs from the station API and run YOLO26n person detection."""

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def positive_rate(value):
    rate = float(value)
    if not math.isfinite(rate) or not 0.01 <= rate <= 30:
        raise argparse.ArgumentTypeError("expected a rate between 0.01 and 30 Hz")
    return rate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="YOLO26n .pt checkpoint or fixed-size .onnx export")
    parser.add_argument("--url", default="http://127.0.0.1:8765", help="station's base URL")
    parser.add_argument("--hz", type=positive_rate, default=1.0, help="maximum rate for sampling new JPEGs")
    parser.add_argument("--conf", type=float, default=0.25, help="person confidence threshold")
    parser.add_argument("--output", type=Path, required=True, help="new run directory")
    parser.add_argument("--limit", type=int, help="stop after collecting this many frames")
    args = parser.parse_args()
    if not 0 <= args.conf <= 1:
        parser.error("--conf must be between 0 and 1")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if not args.model.is_file() or args.model.suffix not in {".pt", ".onnx"}:
        parser.error("model must be an existing .pt or .onnx file")

    import cv2
    import numpy as np
    from ultralytics import YOLO

    model = YOLO(str(args.model), task="detect")
    frame_dir = args.output / "frames"
    args.output.mkdir(parents=True)
    frame_dir.mkdir()
    headers = {}
    if token := os.environ.get("TELLO_API_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"
    request = Request(args.url.rstrip("/") + "/v1/frame.jpg", headers=headers)

    last_frame = None
    count = 0
    with (args.output / "detections.jsonl").open("x", encoding="utf-8", buffering=1) as manifest:
        while args.limit is None or count < args.limit:
            deadline = time.monotonic() + 1 / args.hz
            try:
                with urlopen(request, timeout=5) as response:
                    sampled_ns = int(response.headers["X-Sampled-Monotonic-Ns"])
                    if sampled_ns != last_frame and float(response.headers["X-Frame-Age-Ms"]) < 2000:
                        jpeg = response.read()
                        sampled_at = response.headers["X-Sampled-At"]
                        station_sequence = int(response.headers["X-Frame-Sequence"])
                    else:
                        jpeg = None
            except HTTPError as error:
                error.close()
                if error.code != 503:
                    raise
                jpeg = None

            if jpeg is not None:
                received = datetime.now(timezone.utc).isoformat()
                image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    raise RuntimeError("Could not decode the Tello JPEG")
                (result,) = model.predict(image, imgsz=640, rect=False, device="cpu",
                                          classes=[0], conf=args.conf, verbose=False)
                detections = [
                    {"class_id": 0, "score": score, "xyxy": xyxy}
                    for score, xyxy in zip(result.boxes.conf.tolist(), result.boxes.xyxy.tolist(), strict=True)
                ]
                path = frame_dir / f"{count + 1:06d}.jpg"
                path.write_bytes(jpeg)
                manifest.write(json.dumps({
                    "sequence": count + 1,
                    "station_sequence": station_sequence,
                    "station_utc": sampled_at,
                    "station_monotonic_ns": sampled_ns,
                    "received_utc": received,
                    "rgb_path": path.relative_to(args.output).as_posix(),
                    "detections": detections,
                }, allow_nan=False) + "\n")
                count += 1
                last_frame = sampled_ns

            if args.limit != count:
                time.sleep(max(0, deadline - time.monotonic()))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
