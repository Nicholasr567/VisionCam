"""Hand landmark feature extraction."""

import math

from hand_landmarker import HandLandmarks

WRIST = 0
INDEX_MCP = 5
MIDDLE_MCP = 9
RING_MCP = 13
PINKY_MCP = 17

PALM_LANDMARKS = (
    WRIST,
    INDEX_MCP,
    MIDDLE_MCP,
    RING_MCP,
    PINKY_MCP,
)

FEATURE_LENGTH = 63


def _distance(
    point_a: tuple[float, float],
    point_b: tuple[float, float],
) -> float:
    return math.hypot(point_a[0] - point_b[0], point_a[1] - point_b[1])


def _palm_center(points: list[tuple[float, float]]) -> tuple[float, float]:
    x_values = [points[index][0] for index in PALM_LANDMARKS]
    y_values = [points[index][1] for index in PALM_LANDMARKS]

    return (
        sum(x_values) / len(x_values),
        sum(y_values) / len(y_values),
    )


def _rotate_to_upright(
    points: list[tuple[float, float]],
    center: tuple[float, float],
) -> list[tuple[float, float]]:
    reference_x = points[MIDDLE_MCP][0] - center[0]
    reference_y = points[MIDDLE_MCP][1] - center[1]

    reference_length = math.hypot(reference_x, reference_y)

    if reference_length <= 1e-6:
        return points

    current_angle = math.atan2(reference_y, reference_x)
    target_angle = -math.pi / 2
    rotation = target_angle - current_angle

    cos_rotation = math.cos(rotation)
    sin_rotation = math.sin(rotation)

    rotated_points: list[tuple[float, float]] = []

    for x, y in points:
        delta_x = x - center[0]
        delta_y = y - center[1]

        rotated_x = delta_x * cos_rotation - delta_y * sin_rotation
        rotated_y = delta_x * sin_rotation + delta_y * cos_rotation

        rotated_points.append(
            (
                center[0] + rotated_x,
                center[1] + rotated_y,
            )
        )

    return rotated_points


def extract_hand_features(
    hand: HandLandmarks,
    width: int,
    height: int,
) -> list[float] | None:
    points = [
        (landmark[0] * width, landmark[1] * height)
        for landmark in hand.landmarks
    ]

    center = _palm_center(points)
    hand_size = _distance(points[WRIST], points[MIDDLE_MCP])

    if hand_size <= 1e-6:
        return None

    points = _rotate_to_upright(points, center)

    features: list[float] = []

    for index, (x, y) in enumerate(points):
        features.append((x - center[0]) / hand_size)
        features.append((y - center[1]) / hand_size)
        features.append(hand.landmarks[index][2])

    return features
