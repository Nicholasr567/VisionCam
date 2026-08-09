# 👁️ VisionCam

Real-time computer vision application that detects faces, hands, and recognizes hand gestures (digits 0-5) using your webcam.

## 🚀 Features

- ✅ Real-time face detection
- ✅ Hand landmark tracking (21 points)
- ✅ Digit recognition from hand gestures (0-5)
- ✅ Runs on CPU (no GPU required)
- ✅ 30+ FPS performance

## 📦 Installation

```bash
git clone https://github.com/Nicholasr567/VisionCam.git
cd VisionCam
uv venv .venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
```

## ▶️ Usage

```bash
python src/main.py
```

Press `q` to quit.

## 🏗️ Architecture

```
Webcam → OpenCV → MediaPipe (Face + Hand) → Gesture Classifier → Overlay
```

## 📄 License

MIT

