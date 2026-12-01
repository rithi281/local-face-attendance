# Local Face Attendance System

A locally running face-attendance application using Flask, YOLO face detection and InsightFace/ArcFace embeddings. Registration, face matching and attendance logging are handled locally.

## Features
- Local face registration and recognition
- YOLO face detection
- InsightFace/ArcFace face embeddings
- Attendance logging to CSV
- Flask web interface

## Tech Stack
- Python, Flask
- OpenCV, NumPy, scikit-learn
- Ultralytics YOLO
- InsightFace, ONNX Runtime
- HTML templates

## Setup

1. Install Python and the project dependencies:
   ```bash
   python -m pip install -r requirements.txt
   ```
2. Place the YOLO model file `yolov12s-face.pt` at the path configured in `app.py` (the original project expects `C:/yolov12s-face.pt` on Windows; adjust this path for your machine).
3. Run the application:
   ```bash
   python app.py
   ```
4. Open `http://127.0.0.1:6081` in your browser.

## Privacy note
Face embeddings and attendance records are biometric and personal data. They are generated locally and are deliberately excluded from this repository. Keep these files private, obtain consent from people whose faces are registered, and secure the local project folder.

## Notes
The matching threshold in the source code is a project setting and should be evaluated using appropriate test data. Face recognition may make false matches or miss matches.
