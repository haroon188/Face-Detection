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


def build_net(conf_threshold: float = 0.6) -> tuple[cv2.dnn.Net, float]:
    ensure_model_files()
    net = cv2.dnn.readNetFromCaffe(str(MODEL_PROTO), str(MODEL_WEIGHTS))
    return net, conf_threshold


def draw_detections(frame: np.ndarray, detections: np.ndarray, conf_threshold: float) -> None:
    h, w = frame.shape[:2]
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence < conf_threshold:
            continue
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


def main() -> None:
    net, conf_threshold = build_net()
    cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        raise RuntimeError("Unable to open default camera")

    prev_time = time.time()
    smooth_fps = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Frame grab failed, exiting...")
            break

        frame = cv2.flip(frame, 1)
        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, (300, 300)),
            scalefactor=1.0,
            size=(300, 300),
            mean=(104.0, 177.0, 123.0),
        )
        net.setInput(blob)
        detections = net.forward()
        draw_detections(frame, detections, conf_threshold)

        current_time = time.time()
        fps = 1.0 / (current_time - prev_time)
        prev_time = current_time
        smooth_fps = (smooth_fps * 0.9) + (fps * 0.1)
        cv2.putText(
            frame,
            f"FPS: {smooth_fps:0.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )

        cv2.imshow("Advanced Face Detection (press q to exit)", frame)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()