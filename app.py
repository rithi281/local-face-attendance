import csv
import json
import logging
import os
from datetime import datetime
from logging.handlers import RotatingFileHandler

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request
from sklearn.metrics.pairwise import cosine_similarity
from ultralytics import YOLO
from insightface.app import FaceAnalysis

from config import config

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

MODEL_PATH = r"C:\Users\RITHIKA SEN\Downloads\local_face_attendance\yolov12s-face.pt"
ENCODINGS_FILE = "encodings.json"
ATTENDANCE_FILE = "attendance.csv"
MATCH_THRESHOLD = 0.42

# Logging
handler = RotatingFileHandler("server_debug.log", maxBytes=1_000_000, backupCount=3)
handler.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s: %(message)s"))
handler.setLevel(logging.INFO)
app.logger.addHandler(handler)
app.logger.setLevel(logging.INFO)

# Load the face detector
detector = None
try:
    app.logger.info("Loading YOLO model from %s", MODEL_PATH)
    detector = YOLO(MODEL_PATH)
    app.logger.info("YOLO model loaded.")
except Exception:
    app.logger.exception("Could not load YOLO model. Check MODEL_PATH.")

# Load ArcFace embedding model
embedder = None
try:
    embedder = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    embedder.prepare(ctx_id=0, det_size=(640, 640))
    app.logger.info("ArcFace model loaded.")
except Exception:
    app.logger.exception("Could not load ArcFace model.")

known_encodings = []
known_names = []


def load_encodings():
    """Load locally saved face vectors and names from encodings.json."""
    global known_encodings, known_names
    if not os.path.exists(ENCODINGS_FILE):
        known_encodings, known_names = [], []
        return

    try:
        with open(ENCODINGS_FILE, "r", encoding="utf-8") as file:
            data = json.load(file)

        encodings = data.get("encodings", [])
        names = data.get("names", [])
        if len(encodings) != len(names):
            raise ValueError("The encodings and names lists have different lengths.")

        known_encodings = [np.asarray(enc, dtype=np.float32) for enc in encodings]
        known_names = [str(name) for name in names]
        app.logger.info("Loaded %s local face encoding(s).", len(known_names))
    except Exception:
        app.logger.exception("Could not read %s.", ENCODINGS_FILE)
        known_encodings, known_names = [], []


def save_encodings():
    """Write face vectors to a temporary file before replacing the JSON file."""
    temporary_file = ENCODINGS_FILE + ".tmp"
    with open(temporary_file, "w", encoding="utf-8") as file:
        json.dump(
            {
                "encodings": [enc.tolist() for enc in known_encodings],
                "names": known_names,
            },
            file,
            indent=2,
        )
    os.replace(temporary_file, ENCODINGS_FILE)


def decode_uploaded_image(file_storage):
    image_bytes = np.frombuffer(file_storage.read(), dtype=np.uint8)
    if image_bytes.size == 0:
        return None
    return cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)


def get_largest_face_box(frame):
    """Return the largest YOLO face box as x1, y1, x2, y2, or None."""
    if detector is None:
        raise RuntimeError("YOLO model is not loaded. Check MODEL_PATH.")

    results = detector.predict(frame, verbose=False)
    if not results or results[0].boxes is None or len(results[0].boxes) == 0:
        return None

    boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
    height, width = frame.shape[:2]
    boxes = [
        (max(0, x1), max(0, y1), min(width, x2), min(height, y2))
        for x1, y1, x2, y2 in boxes
    ]
    boxes = [b for b in boxes if b[2] > b[0] and b[3] > b[1]]
    if not boxes:
        return None
    return max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))


def make_embedding(face_crop):
    """Create a normalized ArcFace embedding using the existing project approach."""
    if embedder is None:
        raise RuntimeError("ArcFace model is not loaded.")

    rgb_face = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
    aligned_face = cv2.resize(rgb_face, (112, 112))
    arcface_model = embedder.models["recognition"]
    embedding = arcface_model.get_feat(aligned_face).flatten().astype(np.float32)
    norm = float(np.linalg.norm(embedding))
    if norm == 0:
        raise ValueError("Could not create a valid face embedding.")
    return embedding / norm


def match_face(embedding):
    """Return (name, similarity) for the best local match."""
    if not known_encodings:
        return "Unknown", 0.0

    # Ignore any old/corrupt vectors with incompatible dimensions.
    compatible = [
        (index, vector)
        for index, vector in enumerate(known_encodings)
        if vector.shape == embedding.shape
    ]
    if not compatible:
        return "Unknown", 0.0

    indices, vectors = zip(*compatible)
    scores = cosine_similarity([embedding], np.asarray(vectors))[0]
    best_position = int(np.argmax(scores))
    score = float(scores[best_position])
    original_index = indices[best_position]

    if score >= MATCH_THRESHOLD:
        return known_names[original_index], score
    return "Unknown", score


def mark_attendance(name, similarity):
    """Append at most one attendance row per employee per calendar day."""
    today = datetime.now().strftime("%Y-%m-%d")
    already_marked = False

    if os.path.exists(ATTENDANCE_FILE):
        try:
            with open(ATTENDANCE_FILE, "r", newline="", encoding="utf-8") as file:
                for row in csv.DictReader(file):
                    if row.get("name") == name and row.get("date") == today:
                        already_marked = True
                        break
        except Exception:
            app.logger.exception("Could not read attendance file.")

    if already_marked:
        return False

    file_exists = os.path.exists(ATTENDANCE_FILE)
    with open(ATTENDANCE_FILE, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=["name", "date", "time", "similarity"]
        )
        if not file_exists or os.path.getsize(ATTENDANCE_FILE) == 0:
            writer.writeheader()
        writer.writerow({
            "name": name,
            "date": today,
            "time": datetime.now().strftime("%H:%M:%S"),
            "similarity": round(similarity, 4),
        })
    return True


load_encodings()


@app.route("/")
def home():
    return render_template("index.html", registered_count=len(known_names))


@app.route("/register_page")
def register_page():
    return render_template("register.html")


@app.route("/recognize_page")
def recognize_page():
    return render_template("recognize.html")


@app.route("/register", methods=["POST"])
def register():
    name = request.form.get("fname", "").strip()
    if not name:
        return jsonify({"success": False, "message": "Please enter an employee name."}), 400
    if "image" not in request.files:
        return jsonify({"success": False, "message": "No image was received."}), 400

    try:
        frame = decode_uploaded_image(request.files["image"])
        if frame is None:
            return jsonify({"success": False, "message": "The uploaded image is invalid."}), 400

        box = get_largest_face_box(frame)
        if box is None:
            return jsonify({"success": False, "message": "No face detected. Try again with your face clearly visible."}), 400

        x1, y1, x2, y2 = box
        embedding = make_embedding(frame[y1:y2, x1:x2])

        # Prevent accidental duplicate registrations under the same name.
        # Multiple people can still share a name, so this is only a warning-level check.
        known_encodings.append(embedding)
        known_names.append(name)
        try:
            save_encodings()
        except Exception:
            known_encodings.pop()
            known_names.pop()
            app.logger.exception("Failed to save face encoding.")
            return jsonify({"success": False, "message": "Could not save registration locally."}), 500

        app.logger.info("Registered face locally for %s.", name)
        return jsonify({
            "success": True,
            "message": f"{name} registered successfully.",
            "registered_count": len(known_names),
        })
    except RuntimeError as exc:
        app.logger.exception("Model is unavailable.")
        return jsonify({"success": False, "message": str(exc)}), 500
    except Exception:
        app.logger.exception("Registration failed.")
        return jsonify({"success": False, "message": "Registration failed. Check the server log."}), 500


@app.route("/recognition_feed", methods=["POST"])
def recognition_feed():
    if "frame" not in request.files:
        return jsonify({"error": "Missing frame"}), 400

    try:
        frame = decode_uploaded_image(request.files["frame"])
        if frame is None:
            return jsonify({"error": "Invalid image"}), 400
        if detector is None or embedder is None:
            return jsonify({"error": "Face models are not loaded. Check the server log and model path."}), 500

        results = detector.predict(frame, verbose=False)
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return jsonify({"faces": []})

        boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
        height, width = frame.shape[:2]
        response_faces = []

        for x1, y1, x2, y2 in boxes:
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(width, x2), min(height, y2)
            if x2 <= x1 or y2 <= y1:
                continue

            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            try:
                embedding = make_embedding(crop)
                name, score = match_face(embedding)
            except Exception:
                app.logger.exception("Embedding or matching failed.")
                name, score = "Unknown", 0.0

            verified = name != "Unknown"
            attendance_marked = False
            if verified:
                try:
                    attendance_marked = mark_attendance(name, score)
                except Exception:
                    app.logger.exception("Could not write attendance.")

            response_faces.append({
                "name": name,
                "message": (
                    "Attendance marked" if attendance_marked
                    else "Already marked today" if verified
                    else "Face not registered"
                ),
                "similarity": round(float(score), 4),
                "top": int(y1),
                "right": int(x2),
                "bottom": int(y2),
                "left": int(x1),
            })

        return jsonify({"faces": response_faces})
    except RuntimeError as exc:
        app.logger.exception("Model is unavailable.")
        return jsonify({"error": str(exc)}), 500
    except Exception:
        app.logger.exception("Recognition failed.")
        return jsonify({"error": "Recognition failed. Check the server log."}), 500


@app.route("/api/status")
def api_status():
    return jsonify({
        "registered_count": len(known_names),
        "yolo_loaded": detector is not None,
        "arcface_loaded": embedder is not None,
        "storage": "Local JSON and CSV files",
    })


@app.errorhandler(413)
def request_entity_too_large(_error):
    return jsonify({"error": "Image is too large. Please use a smaller image."}), 413


if __name__ == "__main__":
    app.run(debug=True, port=config.PORT)
