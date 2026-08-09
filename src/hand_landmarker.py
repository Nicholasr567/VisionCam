"""MediaPipe hand landmarker wrapper."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision


HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17)
]


@dataclass(frozen=True)
class HandLandmarks:
    landmarks: list[tuple[float, float, float]]
    handedness: str
    score: float


class HandLandmarker:
    def __init__(self, model_path: Path | str, min_confidence: float = 0.5) -> None:
        base_options = mp_tasks.BaseOptions(model_asset_path=str(model_path))
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=min_confidence,
            min_hand_presence_confidence=min_confidence,
            min_tracking_confidence=min_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)

    def detect(self, bgr_frame: np.ndarray) -> list[HandLandmarks]:
        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        rgb_frame = np.ascontiguousarray(rgb_frame)

        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = self._landmarker.detect(image)

        hands: list[HandLandmarks] = []

        if not result.hand_landmarks:
            return hands

        for i, hand_landmarks in enumerate(result.hand_landmarks):
            points = [(lm.x, lm.y, lm.z) for lm in hand_landmarks]

            handedness_str = "Unknown"
            score = 0.0
            if result.handedness and i < len(result.handedness):
                category = result.handedness[i][0]
                handedness_str = category.category_name
                score = category.score

            hands.append(HandLandmarks(landmarks=points, handedness=handedness_str, score=score))

        return hands

    def close(self) -> None:
        self._landmarker.close()


def draw_hand_landmarks(frame: np.ndarray, hands: list[HandLandmarks], mirror_width: int | None = None) -> None:
    height, width = frame.shape[:2]

    for hand in hands:
        # 1. Disegna le linee (scheletro)
        for start_idx, end_idx in HAND_CONNECTIONS:
            x1_norm = hand.landmarks[start_idx][0]
            x2_norm = hand.landmarks[end_idx][0]

            if mirror_width is not None:
                x1_norm = 1.0 - x1_norm
                x2_norm = 1.0 - x2_norm

            x1 = int(x1_norm * width)
            y1 = int(hand.landmarks[start_idx][1] * height)
            x2 = int(x2_norm * width)
            y2 = int(hand.landmarks[end_idx][1] * height)
            cv2.line(frame, (x1, y1), (x2, y2), (255, 0, 255), 2)

        # 2. Disegna i punti (giunture)
        for x_norm, y_norm, _ in hand.landmarks:
            if mirror_width is not None:
                x_norm = 1.0 - x_norm
            x = int(x_norm * width)
            y = int(y_norm * height)
            cv2.circle(frame, (x, y), 4, (0, 255, 255), -1)

        # 3. Etichetta (Destra/Sinistra)
        if hand.landmarks:
            x0_norm = hand.landmarks[0][0]
            if mirror_width is not None:
                x0_norm = 1.0 - x0_norm

            x0 = int(x0_norm * width)
            y0 = int(hand.landmarks[0][1] * height)
            label = f"{hand.handedness} ({hand.score:.2f})"
            cv2.putText(frame, label, (x0, y0 - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2, cv2.LINE_AA)

HAND_BOX_COLOR = (0, 165, 255)


def hand_bounding_box(
    hand: HandLandmarks,
    width: int,
    height: int,
    mirror_width: int | None = None,
    padding_ratio: float = 0.18,
) -> tuple[int, int, int, int]:
    x_values: list[float] = []
    y_values: list[float] = []

    for landmark in hand.landmarks:
        x = landmark[0] * width

        if mirror_width is not None:
            x = mirror_width - x

        y = landmark[1] * height

        x_values.append(x)
        y_values.append(y)

    min_x = min(x_values)
    max_x = max(x_values)
    min_y = min(y_values)
    max_y = max(y_values)

    box_width = max_x - min_x
    box_height = max_y - min_y

    padding_x = box_width * padding_ratio
    padding_y = box_height * padding_ratio

    x1 = int(max(0, min(min_x - padding_x, width - 1)))
    y1 = int(max(0, min(min_y - padding_y, height - 1)))
    x2 = int(max(0, min(max_x + padding_x, width - 1)))
    y2 = int(max(0, min(max_y + padding_y, height - 1)))

    return x1, y1, x2, y2


def draw_hand_box(
    frame: np.ndarray,
    hand: HandLandmarks,
    mirror_width: int | None = None,
    label: str | None = None,
    color: tuple[int, int, int] = HAND_BOX_COLOR,
    thickness: int = 2,
) -> None:
    height, width = frame.shape[:2]

    x1, y1, x2, y2 = hand_bounding_box(
        hand,
        width,
        height,
        mirror_width=mirror_width,
    )

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

    if label is None:
        return

    label_y = y1 - 12

    if label_y < 25:
        label_y = y1 + 30

    cv2.putText(
        frame,
        label,
        (x1, label_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        color,
        2,
        cv2.LINE_AA,
    )
