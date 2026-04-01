# OpenCV Face Detection

A real-time face detection application using OpenCV's DNN module and a pre-trained SSD
Caffe model.

## Features

- DNN-based face detection (SSD ResNet-10 Caffe model)
- Real-time webcam feed with horizontal mirror flip
- Configurable camera index and confidence threshold via CLI
- Visual bounding boxes with per-face confidence labels
- Live FPS counter and detected face count overlay
- Graceful cleanup on quit, ESC, or Ctrl+C

## Requirements

- Python 3.8+
- OpenCV (`opencv-python`)
- NumPy

## Installation

1. Clone this repository:
```bash
git clone https://github.com/yourusername/Face-Detection.git
cd Face-Detection
```

2. Create a virtual environment (recommended):
```bash
python3 -m venv env
source env/bin/activate  # On Windows: env\Scripts\activate
```

3. Install required packages:
```bash
pip install opencv-python numpy
```

The model files (`deploy.prototxt` and `res10_300x300_ssd_iter_140000.caffemodel`) are
downloaded automatically on first run into the `models/` directory.

## Usage

```bash
python main.py [--camera INDEX] [--confidence THRESHOLD] [--no-flip]
```

### Options

| Flag | Default | Description |
|------|---------|-------------|
| `--camera INDEX` | `0` | Camera device index |
| `--confidence THRESHOLD` | `0.6` | Minimum detection confidence (0–1) |
| `--no-flip` | off | Disable horizontal mirror flip |

### Examples

```bash
# Default webcam, default confidence
python main.py

# Use a second camera with a stricter threshold
python main.py --camera 1 --confidence 0.75

# Disable the mirror flip
python main.py --no-flip
```

### Controls

- Press **`q`** or **`ESC`** to quit
- Press **`Ctrl+C`** in the terminal to quit

## Project Structure

```
Face-Detection/
│
├── main.py          # Main application
├── models/
│   ├── deploy.prototxt                        # DNN architecture (auto-downloaded)
│   └── res10_300x300_ssd_iter_140000.caffemodel  # DNN weights (auto-downloaded)
└── README.md        # This file
```

## How It Works

1. On first run, the app downloads the pre-trained Caffe SSD model into `models/`.
2. OpenCV opens the specified webcam and reads frames in a loop.
3. Each frame is converted to a blob and passed through the DNN.
4. Detections above the confidence threshold are drawn as green bounding boxes with
   confidence percentages.
5. FPS and face count are overlaid on the frame.
6. Resources are released cleanly when the user exits.

## Detection Model

- **Architecture:** ResNet-10 SSD (Single Shot MultiBox Detector)
- **Input size:** 300 × 300 pixels
- **Mean subtraction:** (104.0, 177.0, 123.0)
- **Default confidence threshold:** 60%

## License

This project is open source and available for educational purposes.

## Acknowledgments

- [OpenCV](https://opencv.org/) for the computer vision library and pre-trained model
