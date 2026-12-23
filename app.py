from __future__ import annotations

import asyncio
import base64
import io
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import segno
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel

from detector import CameraPipeline

BASE_DIR = Path(__file__).resolve().parent
CAMERA_INDEX = int(os.environ.get("CAMERA_INDEX", "0"))
pipeline = CameraPipeline(camera_index=CAMERA_INDEX)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    pipeline.start()
    try:
        yield
    finally:
        pipeline.stop()


app = FastAPI(title="Micro QR Code Detector", lifespan=lifespan)


class SettingsUpdate(BaseModel):
    mode: str | None = None
    enhance: bool | None = None
    mirror: bool | None = None
    camera_index: int | None = None


@app.get("/")
async def index():
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.get("/video_feed")
async def video_feed():
    async def frame_generator():
        while True:
            jpeg = pipeline.get_latest_jpeg()
            if jpeg is not None:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n"
                    + jpeg
                    + b"\r\n"
                )
            await asyncio.sleep(0.033)

    return StreamingResponse(
        frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/api/status")
async def get_status() -> dict[str, Any]:
    return pipeline.get_status()


@app.post("/api/settings")
async def update_settings(payload: SettingsUpdate) -> dict[str, Any]:
    return pipeline.update_settings(
        mode=payload.mode,
        enhance=payload.enhance,
        mirror=payload.mirror,
        camera_index=payload.camera_index,
    )


@app.post("/api/history/clear")
async def clear_history() -> dict[str, str]:
    pipeline.clear_history()
    return {"status": "cleared"}


@app.post("/api/scan-image")
async def scan_image(file: UploadFile = File(...)):
    data = await file.read()
    try:
        dets, annotated_jpg = pipeline.detect_image_bytes(data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse(
        {
            "detections": [d.to_dict() for d in dets],
            "annotated_image": (
                f"data:image/jpeg;base64,{base64.b64encode(annotated_jpg).decode()}"
                if annotated_jpg
                else None
            ),
        }
    )


@app.get("/api/generate-micro-qr")
async def generate_micro_qr(
    text: str = Query(default="MICRO123", min_length=1, max_length=35),
    scale: int = Query(default=12, ge=4, le=30),
):
    try:
        qr = segno.make_micro(text)
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Text cannot fit in a Micro QR code: {exc}",
        ) from exc
    buf = io.BytesIO()
    qr.save(buf, kind="png", scale=scale, border=4)
    return Response(content=buf.getvalue(), media_type="image/png")


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("app:app", host="0.0.0.0", port=port, log_level="info")
