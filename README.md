# Face Detection and Recognition using OpenCV

## Project overview
This Python project detects faces from a live webcam feed and draws a bounding box around each detected face. It can also recognize people whose face samples have been collected and used to train a Local Binary Patterns Histograms (LBPH) face recognizer. Faces that do not match a known person are labelled **Unknown**.

## Features
- Live webcam face detection using the Haar Cascade classifier.
- Face sample collection for people who have explicitly agreed to participate.
- Face recognition using OpenCV's LBPH recognizer.
- Bounding boxes and identity labels on the live video.
- Unknown-person label when the match distance is above the configured threshold.

## Technologies
- Python
- OpenCV
- NumPy
- Haar Cascade face detector
- LBPH face recognizer

## Setup
Python 3.9 or later is recommended.

```bash
python -m venv .venv
```

Activate the environment:

**Windows**
```bash
.venv\Scripts\activate
```

**macOS/Linux**
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run face detection
```bash
python main.py
```
The webcam window opens and displays detected faces. Press `Q` to close it. Until a model is trained, the application performs face detection only.

## Enable face recognition
1. Run `python collect_faces.py`.
2. Enter the person's name.
3. Look at the webcam and press `SPACE` to save face samples. Collect up to 40 samples with small changes in head position and lighting. Press `Q` to stop early.
4. Repeat for each consenting person, using a separate name.
5. Run `python train_model.py`.
6. Run `python main.py` again.

The trained model and label mapping are saved in the `models/` folder.

## Project workflow
1. Capture a frame from the webcam.
2. Convert the frame from BGR colour to grayscale.
3. Detect face regions using Haar Cascade.
4. Draw a bounding box around every detected face.
5. If a trained model exists, resize each detected face and pass it to the LBPH recognizer.
6. Display the matching name or `Unknown`.

## Important notes and limitations
- Face recognition is a simple educational demonstration, not a secure identity-verification system.
- LBPH confidence is a distance score, not a probability. A lower score means a closer match; it should not be described as a confidence percentage.
- The threshold in `main.py` is a starting point and may need adjustment for the camera, lighting, and collected samples.
- Recognition accuracy can be affected by lighting, camera quality, pose, and changes in appearance.
- Collect and use face images only with the person's informed consent. Keep the dataset private and delete it when no longer needed.
- Haar Cascade may miss faces or produce false detections in difficult conditions.

## Folder structure
```text
week2_face_detection_recognition/
├── main.py
├── collect_faces.py
├── train_model.py
├── requirements.txt
├── README.md
├── dataset/
└── models/
```

## Submission checklist
- [ ] Install dependencies successfully.
- [ ] Run `collect_faces.py` and collect consenting participant samples.
- [ ] Run `train_model.py` successfully.
- [ ] Run `main.py` and demonstrate face bounding boxes.
- [ ] Demonstrate a known face label and an `Unknown` label, if possible.
- [ ] Include a screenshot or short screen recording of the working application with the submission.
