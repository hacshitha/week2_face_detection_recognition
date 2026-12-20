import cv2
import os
import re

DATASET_DIR = "dataset"
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

def safe_name(name):
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip())
    if not cleaned:
        raise ValueError("Please enter a valid name.")
    return cleaned

def main():
    name = safe_name(input("Enter the person's name: "))
    person_dir = os.path.join(DATASET_DIR, name)
    os.makedirs(person_dir, exist_ok=True)

    detector = cv2.CascadeClassifier(CASCADE_PATH)
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise RuntimeError("Webcam could not be opened.")

    count = len([f for f in os.listdir(person_dir) if f.lower().endswith(".jpg")])
    print("Look at the camera and move your head slightly.")
    print("Press SPACE to save a detected face. Press Q to quit.")

    while count < 40:
        ok, frame = camera.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(gray, 1.2, 5, minSize=(80, 80))

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 220, 0), 2)
            cv2.putText(frame, f"Saved: {count}/40", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 0), 2)

        cv2.imshow("Collect face samples - SPACE saves, Q quits", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        if key == 32 and len(faces) > 0:
            x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
            face = gray[y:y+h, x:x+w]
            face = cv2.resize(face, (200, 200))
            cv2.imwrite(os.path.join(person_dir, f"{count:03d}.jpg"), face)
            count += 1
            print(f"Saved sample {count}/40")

    camera.release()
    cv2.destroyAllWindows()
    print(f"Face samples saved in: {person_dir}")

if __name__ == "__main__":
    main()
