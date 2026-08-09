#!/usr/bin/env bash

set -euo pipefail

MODELS_DIR="models"

FACE_MODEL_URL="https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
FACE_MODEL_PATH="$MODELS_DIR/blaze_face_short_range.tflite"

HAND_MODEL_URL="https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
HAND_MODEL_PATH="$MODELS_DIR/hand_landmarker.task"

mkdir -p "$MODELS_DIR"

download_if_missing() {
    local url="$1"
    local path="$2"

    if [[ -f "$path" ]]; then
        echo "Modello già presente: $path"
    else
        echo "Download di $path"
        curl -L -o "$path" "$url"
    fi
}

download_if_missing "$FACE_MODEL_URL" "$FACE_MODEL_PATH"
download_if_missing "$HAND_MODEL_URL" "$HAND_MODEL_PATH"

echo ""
echo "Modelli MediaPipe pronti nella cartella: $MODELS_DIR"
