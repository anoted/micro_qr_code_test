from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
import zxingcpp


MODE_FORMATS: dict[str, zxingcpp.BarcodeFormats] = {
    "micro_only": zxingcpp.BarcodeFormat.MicroQRCode,
    "micro_and_rmqr": zxingcpp.BarcodeFormat.MicroQRCode | zxingcpp.BarcodeFormat.RMQRCode,
    "all_qr": (
        zxingcpp.BarcodeFormat.MicroQRCode
        | zxingcpp.BarcodeFormat.RMQRCode
        | zxingcpp.BarcodeFormat.QRCode
    ),
}


@dataclass
class Detection:
    text: str
    format: str
    ec_level: str
    orientation: int
    polygon: list[list[int]]
    timestamp: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "format": self.format,
            "ec_level": self.ec_level,
            "orientation": self.orientation,
            "polygon": self.polygon,
            "timestamp": self.timestamp,
        }


class MicroQRDetector:
    """Detects Micro QR codes (and optionally rMQR / standard QR) using zxing-cpp."""

    def __init__(self) -> None:
        self._clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))

    def detect(
        self,
        frame_bgr: np.ndarray,
        mode: str = "micro_only",
        enhance: bool = True,
    ) -> list[Detection]:
        formats = MODE_FORMATS.get(mode, zxingcpp.BarcodeFormat.MicroQRCode)
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        now = time.time()

        results = self._read(gray, formats)
        if results:
            return [self._to_detection(r, now) for r in results]

        if not enhance:
            return []

        # Pass 2: Contrast-enhanced + sharpened full frame (helps low-contrast / slightly blurry codes)
        enhanced = self._clahe.apply(gray)
        blur = cv2.GaussianBlur(enhanced, (0, 0), 1.2)
        sharp = cv2.addWeighted(enhanced, 1.6, blur, -0.6, 0)
        results = self._read(sharp, formats)
        if results:
            return [self._to_detection(r, now) for r in results]

        # Pass 3: 2x upscaled center ROI (Micro QR codes are often physically tiny in frame)
        h, w = gray.shape
        y0, y1 = h // 6, (5 * h) // 6
        x0, x1 = w // 6, (5 * w) // 6
        roi = sharp[y0:y1, x0:x1]
        if roi.size > 0:
            upscaled = cv2.resize(roi, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            results = self._read(upscaled, formats)
            if results:
                return [
                    self._to_detection(r, now, offset=(x0, y0), scale=0.5)
                    for r in results
                ]

        return []

    @staticmethod
    def _read(img: np.ndarray, formats: zxingcpp.BarcodeFormats):
        return zxingcpp.read_barcodes(
            img,
            formats=formats,
            try_rotate=True,
            try_downscale=True,
            try_invert=True,
            binarizer=zxingcpp.Binarizer.LocalAverage,
        )

    @staticmethod
    def _to_detection(
        res: Any,
        timestamp: float,
        offset: tuple[int, int] = (0, 0),
        scale: float = 1.0,
    ) -> Detection:
        pos = res.position
        ox, oy = offset
        pts = [
            [int(round(pos.top_left.x * scale + ox)), int(round(pos.top_left.y * scale + oy))],
            [int(round(pos.top_right.x * scale + ox)), int(round(pos.top_right.y * scale + oy))],
            [int(round(pos.bottom_right.x * scale + ox)), int(round(pos.bottom_right.y * scale + oy))],
            [int(round(pos.bottom_left.x * scale + ox)), int(round(pos.bottom_left.y * scale + oy))],
        ]
        return Detection(
            text=res.text,
            format=str(res.format).replace("BarcodeFormat.", ""),
            ec_level=getattr(res, "ec_level", "") or "",
            orientation=int(getattr(res, "orientation", 0) or 0),
            polygon=pts,
            timestamp=timestamp,
        )


def draw_detections(frame: np.ndarray, detections: list[Detection]) -> np.ndarray:
    out = frame.copy()
    for det in detections:
        pts = np.array(det.polygon, dtype=np.int32).reshape((-1, 1, 2))
        is_micro = "Micro" in det.format
        color = (0, 255, 140) if is_micro else (0, 200, 255)

        # Semi-transparent fill
        overlay = out.copy()
        cv2.fillPoly(overlay, [pts], color)
        cv2.addWeighted(overlay, 0.18, out, 0.82, 0, out)

        # Crisp border + corner markers
        cv2.polylines(out, [pts], isClosed=True, color=color, thickness=3, lineType=cv2.LINE_AA)
        for p in det.polygon:
            cv2.circle(out, (p[0], p[1]), 5, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(out, (p[0], p[1]), 3, color, -1, cv2.LINE_AA)

        # Label pill above top-most point
        min_x = min(p[0] for p in det.polygon)
        min_y = min(p[1] for p in det.polygon)
        label = f"{det.format}: {det.text[:48]}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        lx = max(8, min(min_x, out.shape[1] - tw - 16))
        ly = max(th + 14, min_y - 10)
        cv2.rectangle(out, (lx - 6, ly - th - 8), (lx + tw + 8, ly + baseline + 4), (15, 23, 42), -1)
        cv2.rectangle(out, (lx - 6, ly - th - 8), (lx + tw + 8, ly + baseline + 4), color, 2)
        cv2.putText(
            out,
            label,
            (lx, ly),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return out


class CameraPipeline:
    def __init__(self, camera_index: int = 0, width: int = 1280, height: int = 720) -> None:
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.mode = "micro_only"
        self.enhance = True
        self.mirror = False

        self._detector = MicroQRDetector()
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._reopen_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._latest_jpeg: bytes | None = None
        self._latest_detections: list[Detection] = []
        self._history: deque[dict[str, Any]] = deque(maxlen=50)
        self._last_seen: dict[tuple[str, str], float] = {}
        self._fps: float = 0.0
        self._detect_ms: float = 0.0
        self._frame_size: tuple[int, int] = (0, 0)
        self._camera_ok: bool = False
        self._camera_error: str | None = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=3.0)

    def update_settings(
        self,
        mode: str | None = None,
        enhance: bool | None = None,
        mirror: bool | None = None,
        camera_index: int | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if mode in MODE_FORMATS:
                self.mode = mode
            if enhance is not None:
                self.enhance = bool(enhance)
            if mirror is not None:
                self.mirror = bool(mirror)
            if camera_index is not None and camera_index != self.camera_index:
                self.camera_index = int(camera_index)
                self._reopen_event.set()
        return self.get_status()

    def clear_history(self) -> None:
        with self._lock:
            self._history.clear()
            self._last_seen.clear()

    def get_latest_jpeg(self) -> bytes | None:
        with self._lock:
            return self._latest_jpeg

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "camera_ok": self._camera_ok,
                "camera_error": self._camera_error,
                "camera_index": self.camera_index,
                "resolution": {"width": self._frame_size[0], "height": self._frame_size[1]},
                "fps": round(self._fps, 1),
                "detect_ms": round(self._detect_ms, 1),
                "settings": {
                    "mode": self.mode,
                    "enhance": self.enhance,
                    "mirror": self.mirror,
                },
                "detections": [d.to_dict() for d in self._latest_detections],
                "history": list(self._history),
            }

    def detect_image_bytes(self, image_bytes: bytes) -> tuple[list[Detection], bytes | None]:
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Could not decode uploaded image")
        with self._lock:
            mode = self.mode
            enhance = self.enhance
        dets = self._detector.detect(img, mode=mode, enhance=enhance)
        annotated = draw_detections(img, dets)
        ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 90])
        return dets, (buf.tobytes() if ok else None)

    def _open_camera(self, index: int) -> cv2.VideoCapture | None:
        cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(index)
        if not cap.isOpened():
            cap.release()
            return None
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _make_placeholder(self, message: str) -> bytes:
        canvas = np.full((540, 960, 3), (15, 23, 42), dtype=np.uint8)
        cv2.putText(
            canvas,
            message,
            (40, 270),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (226, 232, 240),
            2,
            cv2.LINE_AA,
        )
        _, buf = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return buf.tobytes()

    def _loop(self) -> None:
        cap: cv2.VideoCapture | None = None
        last_time = time.perf_counter()

        while not self._stop_event.is_set():
            if cap is None or self._reopen_event.is_set():
                self._reopen_event.clear()
                if cap is not None:
                    cap.release()
                    cap = None
                with self._lock:
                    idx = self.camera_index
                cap = self._open_camera(idx)
                if cap is None:
                    with self._lock:
                        self._camera_ok = False
                        self._camera_error = f"Unable to open camera /dev/video{idx}"
                        self._latest_jpeg = self._make_placeholder(self._camera_error)
                    time.sleep(1.0)
                    continue
                with self._lock:
                    self._camera_ok = True
                    self._camera_error = None

            ok, frame = cap.read()
            if not ok or frame is None:
                with self._lock:
                    self._camera_ok = False
                    self._camera_error = "Camera read failed, reconnecting..."
                cap.release()
                cap = None
                time.sleep(0.5)
                continue

            with self._lock:
                mode = self.mode
                enhance = self.enhance
                mirror = self.mirror

            if mirror:
                frame = cv2.flip(frame, 1)

            t0 = time.perf_counter()
            detections = self._detector.detect(frame, mode=mode, enhance=enhance)
            detect_ms = (time.perf_counter() - t0) * 1000.0

            annotated = draw_detections(frame, detections)

            # Subtle center reticle to help aim tiny Micro QR codes
            h, w = annotated.shape[:2]
            cx, cy = w // 2, h // 2
            box = min(w, h) // 4
            reticle_color = (0, 255, 140) if detections else (100, 116, 139)
            corner = 24
            for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                px, py = cx + sx * box, cy + sy * box
                cv2.line(annotated, (px, py), (px - sx * corner, py), reticle_color, 2, cv2.LINE_AA)
                cv2.line(annotated, (px, py), (px, py - sy * corner), reticle_color, 2, cv2.LINE_AA)

            ok_jpg, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 82])
            now_perf = time.perf_counter()
            dt = max(now_perf - last_time, 1e-4)
            last_time = now_perf
            inst_fps = 1.0 / dt

            with self._lock:
                self._camera_ok = True
                self._camera_error = None
                self._frame_size = (w, h)
                self._fps = inst_fps if self._fps == 0 else (0.85 * self._fps + 0.15 * inst_fps)
                self._detect_ms = detect_ms
                self._latest_detections = detections
                if ok_jpg:
                    self._latest_jpeg = buf.tobytes()

                now_wall = time.time()
                for det in detections:
                    key = (det.format, det.text)
                    last_t = self._last_seen.get(key, 0.0)
                    if now_wall - last_t >= 2.0:
                        self._last_seen[key] = now_wall
                        self._history.appendleft(det.to_dict())

        if cap is not None:
            cap.release()
