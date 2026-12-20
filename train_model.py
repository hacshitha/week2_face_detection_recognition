import cv2
import json
import os
import numpy as np

DATASET_DIR = "dataset"
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "face_model.yml")
LABELS_PATH = os.path.join(MODEL_DIR, "labels.json")

def main():
    if not hasattr(cv2, "face"):
        raise RuntimeError("Install opencv-contrib-python (not opencv-python) to use LBPH.")

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    faces, ids = [], []
    labels = {}
    next_id = 0

    if not os.path.isdir(DATASET_DIR):
        raise RuntimeError("Dataset folder not found. Run collect_faces.py first.")

    for person_name in sorted(os.listdir(DATASET_DIR)):
        person_dir = os.path.join(DATASET_DIR, person_name)
        if not os.path.isdir(person_dir):
            continue

        person_samples = 0
        for filename in sorted(os.listdir(person_dir)):
            if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            path = os.path.join(person_dir, filename)
            image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if image is None:
                continue
            faces.append(cv2.resize(image, (200, 200)))
            ids.append(next_id)
            person_samples += 1

        if person_samples:
            labels[str(next_id)] = person_name
            next_id += 1

    if not faces:
        raise RuntimeError("No face samples found. Run collect_faces.py and save samples.")

    os.makedirs(MODEL_DIR, exist_ok=True)
    recognizer.train(faces, np.array(ids, dtype=np.int32))
    recognizer.write(MODEL_PATH)
    with open(LABELS_PATH, "w", encoding="utf-8") as file:
        json.dump(labels, file, indent=2)

    print(f"Training complete. Used {len(faces)} face images.")
    print(f"Model saved to {MODEL_PATH}")

if __name__ == "__main__":
    main()
