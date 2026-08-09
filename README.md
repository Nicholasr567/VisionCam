# 👁️ VisionCam

Real-time computer vision application that detects faces, hands, and recognizes hand gestures (digits 0-5) using your webcam.

## 🚀 Features

- ✅ Real-time face detection
- ✅ Hand landmark tracking (21 points)
- ✅ Digit recognition from hand gestures (0-5)
- ✅ Runs on CPU (no GPU required)
- ✅ 30+ FPS performance

## 📦 Installation

\`\`\`bash
git clone https://github.com/Nicholasr567/VisionCam.git
cd VisionCam
uv venv .venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
\`\`\`

## ▶️ Usage

\`\`\`bash
python src/main.py
\`\`\`

Press `q` to quit.

## 🏗️ Architecture

\`\`\`
Webcam → OpenCV → MediaPipe (Face + Hand) → Gesture Classifier → Overlay
\`\`\`

## 📄 License

MIT
EOF

# File requirements.txt
cat > requirements.txt << 'EOF'
opencv-python>=4.8.0
mediapipe>=0.10.9
numpy>=1.24.0
tensorflow>=2.15.0
matplotlib>=3.7.0
EOF

# File LICENSE (MIT)
cat > LICENSE << 'EOF'
MIT License

Copyright (c) 2026 Nicholasr567

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
