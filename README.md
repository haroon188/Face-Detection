# OpenCV Face Detection

A real-time face detection application using OpenCV with support for multiple detection methods.

## Features

- **Multiple Detection Methods:**
  - Haar Cascade Classifier (fast, classic method)
  - DNN-based face detection (more accurate, modern method)
- Real-time webcam face detection
- Adjustable confidence threshold for DNN method
- Visual bounding boxes around detected faces
- FPS counter for performance monitoring

## Requirements

- Python 3.x
- OpenCV (cv2)
- NumPy

## Installation

1. Clone this repository:
```bash
git clone https://github.com/yourusername/opencv-face-detection.git
cd opencv-face-detection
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

## Usage

Run the face detection application:
```bash
python main.py
```

### Controls

- Press **'q'** to quit the application
- The application will use your default webcam

## Detection Methods

### 1. Haar Cascade
- Uses `haarcascade_frontalface_default.xml`
- Fast and lightweight
- Good for real-time applications

### 2. DNN (Deep Neural Network)
- Uses Caffe model (`res10_300x300_ssd_iter_140000.caffemodel`)
- More accurate face detection
- Better handling of various face orientations
- Confidence threshold: 50%

## Project Structure

```
opencv-face-detection/
│
├── main.py                                    # Main application
├── haarcascade_frontalface_default.xml       # Haar Cascade model
├── res10_300x300_ssd_iter_140000.caffemodel  # DNN Caffe model
├── models/
│   ├── deploy.prototxt                       # DNN architecture
│   └── res10_300x300_ssd_iter_140000.caffemodel
└── README.md                                  # This file
```

## How It Works

The application:
1. Initializes the webcam
2. Loads the DNN face detection model
3. Processes each frame from the webcam
4. Detects faces using the DNN method
5. Draws bounding boxes around detected faces
6. Displays the result in real-time

## License

This project is open source and available for educational purposes.

## Acknowledgments

- OpenCV library for computer vision tools
- Pre-trained Haar Cascade and DNN models from OpenCV
