# Micro QR Code Detector

Live camera Micro QR code detector with a FastAPI web interface powered by `zxing-cpp` and OpenCV.

## Features
- Real-time detection of ISO/IEC 18004 **Micro QR Codes** (M1–M4), with optional modes for **rMQR** and standard **QR Codes**
- Multi-pass enhancement (CLAHE + sharpening + 2× center-ROI upscaling) for small or low-contrast codes
- Live annotated MJPEG camera stream (`/video_feed`) with bounding polygons, FPS/latency stats, and scan history
- Built-in Micro QR generator (`/api/generate-micro-qr`) and image upload scanner (`/api/scan-image`)

## Quick Start

Run the start script — it automatically creates `.venv`, installs dependencies from `requirements.txt`, and starts the web server:

```bash
./start.sh
```

Then open `http://localhost:8000` in your browser.

To force-reinstall dependencies into `.venv`:

```bash
./start.sh --setup
```

### Manual venv Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

### Environment Variables
- `CAMERA_INDEX` (default: `0`) — V4L2 camera index (`/dev/video0`)
- `PORT` (default: `8000`) — HTTP server port
- `VENV_DIR` (default: `.venv`) — Virtual environment directory

## Self-Test

```bash
.venv/bin/python test_detector.py
```
