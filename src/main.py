"""VisionCam: webcam capture, face and hand detection entry point."""

import os
import sys
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import cv2

from face_detector import FaceDetector, draw_face_boxes
from hand_landmarker import HandLandmarker, draw_hand_landmarks
from finger_counter import FingerCountProcessor
from digit_classifier import DigitClassifier, draw_digit_prediction

WINDOW_NAME = "VisionCam"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

FACE_MODEL_PATH = MODELS_DIR / "blaze_face_short_range.tflite"
HAND_MODEL_PATH = MODELS_DIR / "hand_landmarker.task"
MLP_MODEL_PATH = MODELS_DIR / "digit_mlp.keras"
MLP_PREPROCESS_PATH = MODELS_DIR / "digit_mlp_preprocess.npz"


def main() -> None:
    if not FACE_MODEL_PATH.exists() or not HAND_MODEL_PATH.exists():
        print("Modelli MediaPipe non trovati nella cartella models/.")
        sys.exit(1)

    face_detector = FaceDetector(FACE_MODEL_PATH, min_confidence=0.5)
    hand_landmarker = HandLandmarker(HAND_MODEL_PATH, min_confidence=0.5)
    finger_counter = FingerCountProcessor(window_size=7)

    digit_classifier = None

    if MLP_MODEL_PATH.exists() and MLP_PREPROCESS_PATH.exists():
        try:
            digit_classifier = DigitClassifier(
                MLP_MODEL_PATH,
                MLP_PREPROCESS_PATH,
            )
        except Exception as error:
            print(f"Errore durante il caricamento del modello MLP: {error}")
            digit_classifier = None
    else:
        print("Modello MLP non trovato. Uso solo il metodo rule-based.")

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
        frame_height = frame.shape[0]

        draw_face_boxes(display_frame, face_boxes, mirror_width=frame_width)
        draw_hand_landmarks(display_frame, hands, mirror_width=frame_width)
        finger_counter.draw(display_frame, hands, mirror_width=frame_width)

        if digit_classifier is not None:
            for hand_index, hand in enumerate(hands):
                prediction, confidence = digit_classifier.predict_stable(
                    hand_index,
                    hand,
                    frame_width,
                    frame_height,
                )

                draw_digit_prediction(
                    display_frame,
                    hand,
                    prediction,
                    confidence,
                    mirror_width=frame_width,
                )

        cv2.imshow(WINDOW_NAME, display_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    capture.release()
    face_detector.close()
    hand_landmarker.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
