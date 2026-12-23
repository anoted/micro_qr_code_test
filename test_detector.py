import io
import cv2
import numpy as np
import segno
from detector import MicroQRDetector

det = MicroQRDetector()

# Test M1 (numeric), M2, M3, M4 Micro QR codes
samples = [
    ("12345", "M1/M2 numeric"),
    ("MICRO-42", "alphanumeric"),
    ("Hello MicroQR!", "byte/text"),
    ("98765432101234567890", "long numeric"),
]

for text, label in samples:
    qr = segno.make_micro(text)
    buf = io.BytesIO()
    qr.save(buf, kind="png", scale=8, border=4)
    arr = np.frombuffer(buf.getvalue(), dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)

    # Direct detect
    res = det.detect(img, mode="micro_only", enhance=True)
    assert len(res) == 1 and res[0].text == text, f"Direct failed for {label}: {res}"

    # Tiny embedded in 1280x720 frame (simulating webcam distance)
    canvas = np.full((720, 1280, 3), 210, dtype=np.uint8)
    small = cv2.resize(img, (0, 0), fx=0.4, fy=0.4, interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    y0, x0 = 360 - sh // 2, 640 - sw // 2
    canvas[y0:y0 + sh, x0:x0 + sw] = small
    res_small = det.detect(canvas, mode="micro_only", enhance=True)
    assert len(res_small) == 1 and res_small[0].text == text, f"Small failed for {label}: {res_small}"
    print(f"OK [{label}] version={qr.designator} format={res[0].format} ec={res[0].ec_level} text={res[0].text!r}")

# Test camera capture
cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
ok, frame = cap.read()
cap.release()
assert ok and frame is not None, "Failed to read frame from /dev/video0"
print(f"OK [camera] /dev/video0 captured frame shape={frame.shape}")
