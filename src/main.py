"""VisionCam: webcam capture entry point."""

import sys

import cv2

WINDOW_NAME = "VisionCam"


def main() -> None:
    capture = cv2.VideoCapture(0)

    if not capture.isOpened():
        print("Errore: impossibile aprire la webcam.")
        sys.exit(1)

    print("Webcam aperta. Premi 'q' per uscire.")

    while True:
        ret, frame = capture.read()

        if not ret:
            print("Errore: impossibile leggere il frame dalla webcam.")
            break

        frame = cv2.flip(frame, 1)
        cv2.imshow(WINDOW_NAME, frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    capture.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
