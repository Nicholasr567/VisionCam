"""VisionCam: webcam capture, face and hand detection entry point."""

import os
import sys
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import cv2

from face_detector import FaceDetector, draw_face_boxes
from hand_landmarker import HandLandmarker, draw_hand_box
from finger_counter import FingerCountProcessor
from digit_classifier import DigitClassifier
from fps_counter import FPSCounter

WINDOW_NAME = "VisionCam"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

FACE_MODEL_PATH = MODELS_DIR / "blaze_face_short_range.tflite"
HAND_MODEL_PATH = MODELS_DIR / "hand_landmarker.task"
MLP_MODEL_PATH = MODELS_DIR / "digit_mlp.keras"
MLP_PREPROCESS_PATH = MODELS_DIR / "digit_mlp_preprocess.npz"

MODE_RULE = "RULE"
MODE_MLP = "MLP"
MODE_BOTH = "BOTH"

MODE_ORDER = (
    MODE_MLP,
    MODE_RULE,
    MODE_BOTH,
)


def next_mode(current_mode: str) -> str:
    current_index = MODE_ORDER.index(current_mode)
    next_index = (current_index + 1) % len(MODE_ORDER)
    return MODE_ORDER[next_index]


def format_hand_label(
    mode: str,
    rule_count: int,
    mlp_prediction: int | None,
) -> str:
    if mode == MODE_RULE:
        return str(rule_count)

    if mode == MODE_MLP:
        return str(mlp_prediction) if mlp_prediction is not None else "?"

    mlp_text = str(mlp_prediction) if mlp_prediction is not None else "?"
    return f"R:{rule_count} M:{mlp_text}"


def draw_hud(frame, fps: float, mode: str) -> None:
    cv2.putText(
        frame,
        f"Mode: {mode}  (m: switch)",
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (15, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def main() -> None:
    if not FACE_MODEL_PATH.exists() or not HAND_MODEL_PATH.exists():
        print("Modelli MediaPipe non trovati nella cartella models/.")
        sys.exit(1)

    face_detector = FaceDetector(FACE_MODEL_PATH, min_confidence=0.5)
    hand_landmarker = HandLandmarker(HAND_MODEL_PATH, min_confidence=0.5)
    finger_counter = FingerCountProcessor(window_size=7)
    fps_counter = FPSCounter(window_size=30)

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

    display_mode = MODE_MLP if digit_classifier is not None else MODE_RULE

    print("Webcam aperta. Premi 'q' per uscire.")
    print("Premi 'm' per cambiare modalità di visualizzazione.")

    while True:
        ret, frame = capture.read()

        if not ret:
            print("Errore: impossibile leggere il frame dalla webcam.")
            break

        fps_counter.tick()

        face_boxes = face_detector.detect(frame)
        hands = hand_landmarker.detect(frame)

        display_frame = cv2.flip(frame, 1)
        frame_width = frame.shape[1]
        frame_height = frame.shape[0]

        draw_face_boxes(display_frame, face_boxes, mirror_width=frame_width)

        for hand_index, hand in enumerate(hands):
            rule_count = finger_counter.count(
                hand_index,
                hand,
                frame_width,
                frame_height,
            )

            mlp_prediction = None

            if digit_classifier is not None:
                mlp_prediction, _ = digit_classifier.predict_stable(
                    hand_index,
                    hand,
                    frame_width,
                    frame_height,
                )

            label = format_hand_label(
                display_mode,
                rule_count,
                mlp_prediction,
            )

            draw_hand_box(
                display_frame,
                hand,
                mirror_width=frame_width,
                label=label,
            )

        draw_hud(display_frame, fps_counter.fps(), display_mode)

        cv2.imshow(WINDOW_NAME, display_frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        if key == ord("m") and digit_classifier is not None:
            display_mode = next_mode(display_mode)

    capture.release()
    face_detector.close()
    hand_landmarker.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
