"""Interactive dataset collection for hand digit recognition."""

import csv
import os
import sys
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import cv2

from hand_features import FEATURE_LENGTH, extract_hand_features
from hand_landmarker import HandLandmarker, draw_hand_landmarks

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"
DATA_DIR = PROJECT_ROOT / "data"
DATASET_PATH = DATA_DIR / "hand_digits.csv"

WINDOW_NAME = "VisionCam Dataset"

CAPTURE_EVERY_N_FRAMES = 8
CAPTURE_DELAY_FRAMES = 15
MIN_HAND_SCORE = 0.6

LABELS = (0, 1, 2, 3, 4, 5)


def load_counts(path: Path) -> dict[int, int]:
    counts = {label: 0 for label in LABELS}

    if not path.exists():
        return counts

    with path.open(newline="") as file:
        reader = csv.reader(file)
        next(reader, None)

        for row in reader:
            if not row:
                continue

            try:
                label = int(row[0])
            except ValueError:
                continue

            if label in counts:
                counts[label] += 1

    return counts


def write_header_if_needed(path: Path) -> None:
    if path.exists() and path.stat().st_size > 0:
        return

    header = ["label"] + [f"f{i}" for i in range(FEATURE_LENGTH)]

    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)


def write_sample(path: Path, label: int, features: list[float]) -> None:
    write_header_if_needed(path)

    with path.open("a", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([label, *features])


def select_best_hand(hands):
    return max(hands, key=lambda hand: hand.score)


def draw_hud(
    frame,
    counts: dict[int, int],
    active_label: int | None,
    is_capturing: bool,
) -> None:
    lines = [
        "0-5: start/stop label",
        "q: quit",
    ]

    if active_label is None:
        lines.append("Active: -")
    elif is_capturing:
        lines.append(f"Active: {active_label} [capturing]")
    else:
        lines.append(f"Active: {active_label} [prepare]")

    for label in LABELS:
        lines.append(f"{label}: {counts[label]}")

    y = 30

    for line in lines:
        cv2.putText(
            frame,
            line,
            (15, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        y += 28


def main() -> None:
    if not MODEL_PATH.exists():
        print("Modello hand landmarker non trovato.")
        sys.exit(1)

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    hand_landmarker = HandLandmarker(MODEL_PATH, min_confidence=0.5)
    counts = load_counts(DATASET_PATH)

    capture = cv2.VideoCapture(0)

    if not capture.isOpened():
        print("Errore: impossibile aprire la webcam.")
        hand_landmarker.close()
        sys.exit(1)

    active_label: int | None = None
    active_since = 0
    frame_index = 0

    print("Raccolta dataset avviata.")
    print("Premi 0-5 per attivare/disattivare una label.")
    print("Premi q per uscire.")

    while True:
        ret, frame = capture.read()

        if not ret:
            print("Errore: impossibile leggere il frame dalla webcam.")
            break

        hands = hand_landmarker.detect(frame)

        display_frame = cv2.flip(frame, 1)
        frame_width = frame.shape[1]
        frame_height = frame.shape[0]

        draw_hand_landmarks(display_frame, hands, mirror_width=frame_width)

        is_capturing = False

        if active_label is not None:
            ready = frame_index - active_since >= CAPTURE_DELAY_FRAMES
            capture_frame = frame_index % CAPTURE_EVERY_N_FRAMES == 0

            if ready and capture_frame and hands:
                hand = select_best_hand(hands)

                if hand.score >= MIN_HAND_SCORE:
                    features = extract_hand_features(
                        hand,
                        frame_width,
                        frame_height,
                    )

                    if features is not None and len(features) == FEATURE_LENGTH:
                        write_sample(DATASET_PATH, active_label, features)
                        counts[active_label] += 1
                        is_capturing = True

        draw_hud(display_frame, counts, active_label, is_capturing)

        cv2.imshow(WINDOW_NAME, display_frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        if ord("0") <= key <= ord("5"):
            pressed_label = key - ord("0")

            if active_label == pressed_label:
                active_label = None
            else:
                active_label = pressed_label
                active_since = frame_index

        frame_index += 1

    capture.release()
    hand_landmarker.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
