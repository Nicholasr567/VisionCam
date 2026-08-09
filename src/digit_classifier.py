"""MLP digit classifier wrapper."""

import os
from collections import Counter, deque
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import cv2
import numpy as np
from tensorflow import keras

from hand_features import extract_hand_features
from hand_landmarker import HandLandmarks

WRIST = 0

DEFAULT_WINDOW_SIZE = 7
DEFAULT_MIN_CONFIDENCE = 0.55


class DigitClassifier:
    def __init__(
        self,
        model_path: Path | str,
        preprocess_path: Path | str,
        window_size: int = DEFAULT_WINDOW_SIZE,
        min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    ) -> None:
        self._model = keras.models.load_model(str(model_path), compile=False)

        preprocess = np.load(str(preprocess_path))
        self._mean = preprocess["mean"].astype(np.float32)
        self._std = preprocess["std"].astype(np.float32)

        self._window_size = window_size
        self._min_confidence = min_confidence
        self._histories: dict[int, deque[int]] = {}

    def predict_raw(
        self,
        hand: HandLandmarks,
        width: int,
        height: int,
    ) -> tuple[int, float] | None:
        features = extract_hand_features(hand, width, height)

        if features is None:
            return None

        features_array = np.asarray(features, dtype=np.float32).reshape(1, -1)
        features_array = (features_array - self._mean) / self._std

        probabilities = self._model(features_array, training=False).numpy()[0]

        label = int(np.argmax(probabilities))
        confidence = float(probabilities[label])

        return label, confidence

    def predict_stable(
        self,
        hand_index: int,
        hand: HandLandmarks,
        width: int,
        height: int,
    ) -> tuple[int | None, float]:
        raw_prediction = self.predict_raw(hand, width, height)

        if raw_prediction is None:
            return None, 0.0

        label, confidence = raw_prediction

        history = self._histories.setdefault(
            hand_index,
            deque(maxlen=self._window_size),
        )

        if confidence >= self._min_confidence:
            history.append(label)

        if not history:
            return None, confidence

        stable_label = Counter(history).most_common(1)[0][0]

        return stable_label, confidence

    def reset(self) -> None:
        self._histories.clear()


def draw_digit_prediction(
    frame: np.ndarray,
    hand: HandLandmarks,
    prediction: int | None,
    confidence: float,
    mirror_width: int | None = None,
) -> None:
    height, width = frame.shape[:2]

    wrist_x_normalized = hand.landmarks[WRIST][0]

    if mirror_width is not None:
        wrist_x_normalized = 1.0 - wrist_x_normalized

    wrist_x = int(wrist_x_normalized * width)
    wrist_y = int(hand.landmarks[WRIST][1] * height)

    if prediction is None:
        text = "MLP: -"
    else:
        text = f"MLP: {prediction} ({confidence:.2f})"

    cv2.putText(
        frame,
        text,
        (wrist_x - 20, wrist_y - 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 200, 255),
        2,
        cv2.LINE_AA,
    )
