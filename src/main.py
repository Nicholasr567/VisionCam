"""VisionCam: webcam capture, face and hand detection entry point."""

import os
import sys
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import cv2

from face_detector import FaceDetector, draw_face_boxes
from hand_landmarker import HandLandmarker, draw_hand_landmarks
from finger_counter import FingerCountProcessor

WINDOW_NAME = "VisionCam"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
FACE_MODEL_PATH = PROJECT_ROOT / "models" / "blaze_face_short_range.tflite"
HAND_MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"


def main() -> None:
    if not FACE_MODEL_PATH.exists() or not HAND_MODEL_PATH.exists():
        print("Modelli non trovati nella cartella models/.")
        sys.exit(1)

    face_detector = FaceDetector(FACE_MODEL_PATH, min_confidence=0.5)
    hand_landmarker = HandLandmarker(HAND_MODEL_PATH, min_confidence=0.5)
    finger_counter = FingerCountProcessor(window_size=7)

    capture = cv2.VideoCapture(0)

    if not capture.isOpened():
        print("Errore: impossibile aprire la webcam.")
        face_detector.close()
        hand_landmarker.close()
        sys.exit(1)

    print("Webcam aperta. Premi 'q' per uscire.")

    while True:
        ret, frame = capture.read()

        if not ret:
            print("Errore: impossibile leggere il frame dalla webcam.")
            break

        face_boxes = face_detector.detect(frame)
        hands = hand_landmarker.detect(frame)

        display_frame = cv2.flip(frame, 1)
        frame_width = frame.shape[1]

        draw_face_boxes(display_frame, face_boxes, mirror_width=frame_width)
        draw_hand_landmarks(display_frame, hands, mirror_width=frame_width)
        finger_counter.draw(display_frame, hands, mirror_width=frame_width)

        cv2.imshow(WINDOW_NAME, display_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    capture.release()
    face_detector.close()
    hand_landmarker.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
