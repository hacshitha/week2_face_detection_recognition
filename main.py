import cv2
import json
import os
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "face_model.yml")
LABELS_PATH = os.path.join(BASE_DIR, "models", "labels.json")
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

def load_recognizer():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(LABELS_PATH):
        return None, {}
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(MODEL_PATH)
    with open(LABELS_PATH, "r", encoding="utf-8") as file:
        labels = json.load(file)
    return recognizer, {int(k): v for k, v in labels.items()}

def main():
    face_detector = cv2.CascadeClassifier(CASCADE_PATH)
    if face_detector.empty():
        raise RuntimeError("Could not load the OpenCV Haar Cascade file.")

    recognizer, labels = load_recognizer()
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise RuntimeError("Webcam could not be opened. Check camera permissions.")

    print("Face Detection & Recognition started.")
    print("Press Q to quit.")
    if recognizer is None:
        print("No trained face model found. Detection will work; recognition is unavailable.")
        print("Add face samples using collect_faces.py, then run train_model.py.")

    while True:
        ok, frame = camera.read()
        if not ok:
            print("Could not read a frame from the webcam.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_detector.detectMultiScale(
            gray, scaleFactor=1.2, minNeighbors=5, minSize=(60, 60)
        )

        for (x, y, w, h) in faces:
            face_roi = gray[y:y+h, x:x+w]
            label_text = "Face detected"

            if recognizer is not None:
                resized = cv2.resize(face_roi, (200, 200))
                person_id, confidence = recognizer.predict(resized)
                # LBPH confidence is a distance: smaller values indicate a closer match.
                if confidence < 75 and person_id in labels:
                    label_text = f"{labels[person_id]} ({confidence:.0f})"
                else:
                    label_text = "Unknown"

            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 220, 0), 2)
            cv2.putText(frame, label_text, (x, max(25, y-10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 0), 2)

        cv2.imshow("Face Detection and Recognition - Q to quit", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
