"""VisionCam: webcam capture and face detection entry point."""

import sys
from pathlib import Path

import cv2

from face_detector import FaceDetector, draw_face_boxes

WINDOW_NAME = "VisionCam"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "blaze_face_short_range.tflite"


def main() -> None:
    if not MODEL_PATH.exists():
        print(f"Modello non trovato: {MODEL_PATH}")
        print("Scarica il modello nella cartella models/ prima di avviare il programma.")
        sys.exit(1)

    detector = FaceDetector(MODEL_PATH, min_confidence=0.5)
    capture = cv2.VideoCapture(0)

    if not capture.isOpened():
        print("Errore: impossibile aprire la webcam.")
        detector.close()
        sys.exit(1)

    print("Webcam aperta. Premi 'q' per uscire.")

    while True:
        ret, frame = capture.read()

        if not ret:
            print("Errore: impossibile leggere il frame dalla webcam.")
            break

        frame = cv2.flip(frame, 1)
        boxes = detector.detect(frame)
        draw_face_boxes(frame, boxes)

        cv2.imshow(WINDOW_NAME, frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    capture.release()
    detector.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
