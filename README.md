# VisionCam

VisionCam is a real-time computer vision project based on webcam input.

The application detects faces, tracks hand landmarks, and estimates the number shown with the fingers.

The project uses:

- OpenCV for video capture;
- MediaPipe for face detection and hand landmark detection;
- a rule-based method for finger counting;
- a small TensorFlow/Keras MLP trained on hand landmarks to recognize digits 0-5.

## Features

- Real-time face detection.
- Real-time hand landmark detection.
- Hand bounding box overlay.
- Rule-based finger counting.
- MLP-based digit recognition.
- Switch between rule-based, MLP, or combined output.
- FPS counter.
- Modular pipeline designed to be extended.

## Architecture

The main pipeline is:

```text
webcam
  → OpenCV frame
  → MediaPipe Face Detection
  → MediaPipe Hand Landmarker
  → landmark feature extraction
  → rule-based counting / MLP prediction
  → graphical overlay
  → video output
```

Main modules:

```text
src/
├── main.py                 # real-time entry point
├── face_detector.py        # MediaPipe face detection
├── hand_landmarker.py      # MediaPipe hand landmark detection and overlay
├── finger_counter.py       # rule-based finger counting
├── hand_features.py        # normalized landmark feature extraction
├── digit_classifier.py     # MLP digit recognition wrapper
├── collect_dataset.py      # dataset collection tool
├── train_mlp.py            # MLP training script
└── fps_counter.py          # FPS measurement utility
```

## Requirements

- Python 3.12
- webcam
- Linux/macOS/Windows
- Python dependencies listed in `requirements.txt`

This project was developed on Arch Linux using Python 3.12 and `uv`.

## Installation

Clone the repository:

```bash
git clone https://github.com/Nicholasr567/VisionCam.git
cd VisionCam
```

Create a Python 3.12 virtual environment.

Using `uv`:

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
```

Or using `python -m venv`:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Download the MediaPipe models:

```bash
./scripts/download_models.sh
```

The models are saved inside:

```text
models/
```

MediaPipe models are not included in the repository.

## Usage

With the virtual environment activated:

```bash
python src/main.py
```

At startup, the application loads:

```text
models/blaze_face_short_range.tflite
models/hand_landmarker.task
```

If a trained MLP model is available, it also loads:

```text
models/digit_mlp.keras
models/digit_mlp_preprocess.npz
```

If the MLP model is not found, the application falls back to the rule-based method.

## Controls

While running:

| Key | Action |
|---|---|
| `q` | quit the application |
| `m` | switch display mode |

Available modes:

| Mode | Description |
|---|---|
| `MLP` | show only the MLP prediction |
| `RULE` | show only the rule-based count |
| `BOTH` | show both predictions |

## Dataset and MLP training

The MLP model is not included in the repository.

You can train your own model by collecting a personal dataset.

### 1. Collect data

```bash
python src/collect_dataset.py
```

Keys:

| Key | Action |
|---|---|
| `0-5` | start/stop collection for that class |
| `q` | quit |

Suggested classes:

```text
0 = closed fist
1 = one finger
2 = two fingers
3 = three fingers
4 = four fingers
5 = open hand
```

Samples are saved to:

```text
data/hand_digits.csv
```

The `data/` folder is not versioned.

### 2. Train the model

```bash
python src/train_mlp.py
```

The training script:

- loads the dataset;
- applies data augmentation to the training set;
- trains a small MLP;
- saves the model and preprocessing files to `models/`.

Generated files:

```text
models/digit_mlp.keras
models/digit_mlp_preprocess.npz
data/training_history.png
```

Trained model files are not versioned.

## Technical notes

Hand landmarks are normalized before being used:

- palm-based centering;
- scaling based on hand size;
- rotation toward a consistent orientation.

This helps the model focus on hand shape instead of hand position inside the frame.

## Troubleshooting

### The webcam does not open

Check whether the video device is visible:

```bash
ls /dev/video*
```

Make sure no other application is using the webcam.

### TensorFlow / CUDA warnings

Messages like:

```text
Could not find cuda drivers on your machine, GPU will not be used.
```

are normal if you are using the standard TensorFlow wheel without CUDA.

For this project, CPU inference is enough.

### Qt / Wayland warnings

On Linux with Wayland, Qt-related warnings about plugins or fonts may appear.

If the video window works correctly, they can usually be ignored.

### Model not found

If MediaPipe models are missing, run:

```bash
./scripts/download_models.sh
```

If the MLP model is missing, train it:

```bash
python src/train_mlp.py
```

## License

This project is released under the MIT License.

The MediaPipe models downloaded by the script are provided by Google and are subject to their respective terms.
