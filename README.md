# Micro QR Code Detector

Live camera Micro QR code detector with a FastAPI web interface powered by `zxing-cpp` and OpenCV.

## Features
- Real-time detection of ISO/IEC 18004 **Micro QR Codes** (M1–M4), with optional modes for **rMQR** and standard **QR Codes**
- Multi-pass enhancement (CLAHE + sharpening + 2× center-ROI upscaling) for small or low-contrast codes
- Live annotated MJPEG camera stream (`/video_feed`) with bounding polygons, FPS/latency stats, and scan history
- Built-in Micro QR generator (`/api/generate-micro-qr`) and image upload scanner (`/api/scan-image`)

## Quick Start

Install dependencies (e.g. in your conda environment):

```bash
pip install fastapi uvicorn opencv-python zxing-cpp segno python-multipart numpy
```

Run the webapp:

```bash
python app.py
```

Then open `http://localhost:8000` in your browser.

### Environment Variables
- `CAMERA_INDEX` (default: `0`) — V4L2 camera index (`/dev/video0`)
- `PORT` (default: `8000`) — HTTP server port

## Self-Test

```bash
python test_detector.py
```
