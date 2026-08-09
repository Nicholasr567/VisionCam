"""MediaPipe face detection wrapper."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision


@dataclass(frozen=True)
class FaceBox:
    x: int
    y: int
    width: int
    height: int
    confidence: float


class FaceDetector:
    def __init__(self, model_path: Path | str, min_confidence: float = 0.5) -> None:
        base_options = mp_tasks.BaseOptions(model_asset_path=str(model_path))
        options = vision.FaceDetectorOptions(
            base_options=base_options,
            min_detection_confidence=min_confidence,
        )
        self._detector = vision.FaceDetector.create_from_options(options)

    def detect(self, bgr_frame: np.ndarray) -> list[FaceBox]:
        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        rgb_frame = np.ascontiguousarray(rgb_frame)

        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = self._detector.detect(image)

        boxes: list[FaceBox] = []

        for detection in result.detections:
            bbox = detection.bounding_box
            confidence = detection.categories[0].score if detection.categories else 0.0

            boxes.append(
                FaceBox(
                    x=int(bbox.origin_x),
                    y=int(bbox.origin_y),
                    width=int(bbox.width),
                    height=int(bbox.height),
                    confidence=float(confidence),
                )
            )

        return boxes

    def close(self) -> None:
        self._detector.close()


def draw_face_boxes(frame: np.ndarray, boxes: list[FaceBox], mirror_width: int | None = None) -> None:
    height, width = frame.shape[:2]

    for box in boxes:
        box_x = box.x

        # Se stiamo disegnando su un'immagine specchiata, invertiamo la coordinata X
        if mirror_width is not None:
            box_x = mirror_width - (box.x + box.width)

        x1 = max(0, min(box_x, width - 1))
        y1 = max(0, min(box.y, height - 1))
        x2 = max(0, min(box_x + box.width, width - 1))
        y2 = max(0, min(box.y + box.height, height - 1))

        if x2 <= x1 or y2 <= y1:
            continue

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        label = f"{box.confidence:.2f}"
        label_y = max(20, y1 - 8)

        cv2.putText(
            frame,
            label,
            (x1, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )
