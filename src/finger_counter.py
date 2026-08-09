"""Rule-based finger counting logic."""

import math
from collections import Counter, deque

import cv2
import numpy as np

from hand_landmarker import HandLandmarks

WRIST = 0
THUMB_CMC = 1
THUMB_MCP = 2
THUMB_IP = 3
THUMB_TIP = 4

INDEX_MCP = 5
INDEX_PIP = 6
INDEX_TIP = 8

MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_TIP = 12

RING_MCP = 13
RING_PIP = 14
RING_TIP = 16

PINKY_MCP = 17
PINKY_PIP = 18
PINKY_TIP = 20

PALM_LANDMARKS = (
    WRIST,
    INDEX_MCP,
    MIDDLE_MCP,
    RING_MCP,
    PINKY_MCP,
)

THUMB_ENTER_ANGLE = 130.0
THUMB_EXIT_ANGLE = 100.0
THUMB_ENTER_MARGIN = 0.05
THUMB_EXIT_MARGIN = 0.0

DEFAULT_SMOOTHING_WINDOW = 7


def _to_pixel_points(
    hand: HandLandmarks,
    width: int,
    height: int,
) -> list[tuple[float, float]]:
    return [(point[0] * width, point[1] * height) for point in hand.landmarks]


def _distance(
    point_a: tuple[float, float],
    point_b: tuple[float, float],
) -> float:
    return math.hypot(point_a[0] - point_b[0], point_a[1] - point_b[1])


def _angle_at(
    point_a: tuple[float, float],
    point_b: tuple[float, float],
    point_c: tuple[float, float],
) -> float:
    vector_1_x = point_a[0] - point_b[0]
    vector_1_y = point_a[1] - point_b[1]

    vector_2_x = point_c[0] - point_b[0]
    vector_2_y = point_c[1] - point_b[1]

    dot_product = vector_1_x * vector_2_x + vector_1_y * vector_2_y

    norm_1 = math.hypot(vector_1_x, vector_1_y)
    norm_2 = math.hypot(vector_2_x, vector_2_y)

    if norm_1 == 0.0 or norm_2 == 0.0:
        return 0.0

    cosine = max(-1.0, min(1.0, dot_product / (norm_1 * norm_2)))
    return math.degrees(math.acos(cosine))


def _palm_center(points: list[tuple[float, float]]) -> tuple[float, float]:
    x_values = [points[index][0] for index in PALM_LANDMARKS]
    y_values = [points[index][1] for index in PALM_LANDMARKS]

    return (
        sum(x_values) / len(x_values),
        sum(y_values) / len(y_values),
    )


class FingerCountProcessor:
    def __init__(self, window_size: int = DEFAULT_SMOOTHING_WINDOW) -> None:
        self._window_size = window_size
        self._count_histories: dict[int, deque[int]] = {}
        self._thumb_states: dict[int, bool] = {}

    def reset(self) -> None:
        self._count_histories.clear()
        self._thumb_states.clear()

    def count(
        self,
        hand_index: int,
        hand: HandLandmarks,
        width: int,
        height: int,
    ) -> int:
        return self._stable_count(hand_index, hand, width, height)

    def draw(
        self,
        frame: np.ndarray,
        hands: list[HandLandmarks],
        mirror_width: int | None = None,
    ) -> None:
        height, width = frame.shape[:2]

        for hand_index, hand in enumerate(hands):
            count = self._stable_count(hand_index, hand, width, height)

            wrist_x_normalized = hand.landmarks[WRIST][0]

            if mirror_width is not None:
                wrist_x_normalized = 1.0 - wrist_x_normalized

            wrist_x = int(wrist_x_normalized * width)
            wrist_y = int(hand.landmarks[WRIST][1] * height)

            cv2.putText(
                frame,
                str(count),
                (wrist_x - 20, wrist_y - 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                2.0,
                (0, 255, 0),
                4,
                cv2.LINE_AA,
            )

    def _stable_count(
        self,
        hand_index: int,
        hand: HandLandmarks,
        width: int,
        height: int,
    ) -> int:
        points = _to_pixel_points(hand, width, height)
        count = 0

        if points[INDEX_TIP][1] < points[INDEX_PIP][1]:
            count += 1

        if points[MIDDLE_TIP][1] < points[MIDDLE_PIP][1]:
            count += 1

        if points[RING_TIP][1] < points[RING_PIP][1]:
            count += 1

        if points[PINKY_TIP][1] < points[PINKY_PIP][1]:
            count += 1

        if self._update_thumb_state(hand_index, points):
            count += 1

        history = self._count_histories.setdefault(
            hand_index,
            deque(maxlen=self._window_size),
        )

        history.append(count)

        return Counter(history).most_common(1)[0][0]

    def _update_thumb_state(
        self,
        hand_index: int,
        points: list[tuple[float, float]],
    ) -> bool:
        thumb_angle = _angle_at(
            points[THUMB_CMC],
            points[THUMB_MCP],
            points[THUMB_TIP],
        )

        palm_center = _palm_center(points)
        hand_size = _distance(points[WRIST], points[MIDDLE_MCP])

        state = self._thumb_states.get(hand_index, False)

        if hand_size == 0.0:
            return state

        thumb_tip_to_palm = _distance(points[THUMB_TIP], palm_center)
        thumb_mcp_to_palm = _distance(points[THUMB_MCP], palm_center)
        thumb_extension = thumb_tip_to_palm - thumb_mcp_to_palm

        if state:
            if (
                thumb_angle < THUMB_EXIT_ANGLE
                or thumb_extension < THUMB_EXIT_MARGIN * hand_size
            ):
                state = False
        else:
            if (
                thumb_angle > THUMB_ENTER_ANGLE
                and thumb_extension > THUMB_ENTER_MARGIN * hand_size
            ):
                state = True

        self._thumb_states[hand_index] = state
        return state
