import argparse
import time
import urllib.request
from pathlib import Path
from urllib.error import HTTPError, URLError

import cv2
import numpy as np

MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_DIR.mkdir(exist_ok=True)

MODEL_PROTO = MODEL_DIR / "deploy.prototxt"
MODEL_WEIGHTS = MODEL_DIR / "res10_300x300_ssd_iter_140000.caffemodel"
MODEL_PROTO_URL = (
    "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/"
    "face_detector/deploy.prototxt"
)
MODEL_WEIGHTS_URL = (
    "https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face_detector_20170830/"
    "res10_300x300_ssd_iter_140000.caffemodel"
)

MAX_FRAME_FAILURES = 10


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-time DNN face detection via webcam.")
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera device index (default: 0)",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.6,
        help="Minimum confidence threshold for detections, 0–1 (default: 0.6)",
    )
    parser.add_argument(
        "--no-flip",
        action="store_true",
        help="Disable horizontal mirror flip of the video feed",
    )
    return parser.parse_args()


def download_file(url: str, dest: Path) -> None:
    if dest.exists():
        return
    print(f"Downloading {dest.name}...")
    try:
        urllib.request.urlretrieve(url, dest)
    except (HTTPError, URLError) as exc:
        raise RuntimeError(
            f"Failed to download {url}. "
            "Please check your internet connection or download the file manually "
            f"and place it at {dest}."
        ) from exc
    print(f"Saved to {dest}")


def ensure_model_files() -> None:
    download_file(MODEL_PROTO_URL, MODEL_PROTO)
    download_file(MODEL_WEIGHTS_URL, MODEL_WEIGHTS)


def load_net() -> cv2.dnn.Net:
    ensure_model_files()
    return cv2.dnn.readNetFromCaffe(str(MODEL_PROTO), str(MODEL_WEIGHTS))


def draw_detections(
    frame: np.ndarray, detections: np.ndarray, conf_threshold: float
) -> int:
    """Draw bounding boxes and confidence labels for each detection above the threshold.

    Returns the number of faces drawn.
    """
    h, w = frame.shape[:2]
    face_count = 0
    for i in range(detections.shape[2]):
        confidence = float(detections[0, 0, i, 2])
        if confidence < conf_threshold:
            continue
        face_count += 1
        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        (x1, y1, x2, y2) = box.astype("int")
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"{confidence * 100:.1f}%"
        cv2.putText(
            frame,
            label,
            (x1, y1 - 10 if y1 - 10 > 10 else y1 + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )
    return face_count


def main() -> None:
    args = parse_args()

    net = load_net()
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open camera (index {args.camera})")

    prev_time = time.time()
    smooth_fps = 0.0
    consecutive_failures = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                consecutive_failures += 1
                if consecutive_failures >= MAX_FRAME_FAILURES:
                    print(
                        f"Frame grab failed {MAX_FRAME_FAILURES} times in a row, exiting..."
                    )
                    break
                continue
            consecutive_failures = 0

            if not args.no_flip:
                frame = cv2.flip(frame, 1)

            blob = cv2.dnn.blobFromImage(
                frame,
                scalefactor=1.0,
                size=(300, 300),
                mean=(104.0, 177.0, 123.0),
            )
            net.setInput(blob)
            detections = net.forward()
            face_count = draw_detections(frame, detections, args.confidence)

            current_time = time.time()
            elapsed = current_time - prev_time
            if elapsed > 0:
                fps = 1.0 / elapsed
                smooth_fps = smooth_fps * 0.85 + fps * 0.15
            prev_time = current_time

            cv2.putText(
                frame,
                f"FPS: {smooth_fps:.1f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                frame,
                f"Faces: {face_count}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )

            cv2.imshow("Face Detection  (press q or ESC to exit)", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()