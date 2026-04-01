from fastapi import FastAPI, UploadFile, File, Header, HTTPException
from PIL import Image
import io
import base64
import os
import time
import numpy as np
from sqlalchemy import select

from service.inference import InferenceEngine
from service.db import engine as db_engine, SessionLocal
from service.models import RequestLog
from service.db import Base

Base.metadata.create_all(bind=db_engine)

app = FastAPI()

WEIGHTS_PATH = os.getenv("WEIGHTS_PATH", os.path.join("model", "new_unet_model.pth"))
ml_engine = InferenceEngine(WEIGHTS_PATH)

def pil_to_b64_png(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


@app.post("/forward")
async def forward(
    image: UploadFile = File(...),
    x_threshold: float = Header(0.5),
):
    start_time = time.perf_counter()

    try:
        raw = await image.read()
        img_orig = Image.open(io.BytesIO(raw))

    except Exception:
        processing_ms = (time.perf_counter() - start_time) * 1000
        db = SessionLocal()
        db.add(RequestLog(
            status_code=400,
            processing_ms=processing_ms,
            width=None,
            height=None,
            error="bad_request"
        ))
        db.commit()
        db.close()

        raise HTTPException(status_code=400, detail="bad request")

    try:
        mask_img = ml_engine.predict_mask(img_orig, threshold=x_threshold)
        mask_b64 = pil_to_b64_png(mask_img)

        processing_ms = (time.perf_counter() - start_time) * 1000

        db = SessionLocal()
        db.add(
            RequestLog(
                status_code=200,
                processing_ms=processing_ms,
                width=img_orig.size[0],
                height=img_orig.size[1],
                error=None
            )
        )
        db.commit()
        db.close()

        return {
            "image_base64": mask_b64
        }

    except Exception:
        processing_ms = (time.perf_counter() - start_time) * 1000
        db = SessionLocal()
        db.add(
            RequestLog(
                status_code=403,
                processing_ms=processing_ms,
                width=img_orig.size[0],
                height=img_orig.size[1],
                error="model_failed"
            )
        )
        db.commit()
        db.close()

        raise HTTPException(status_code=403, detail="модель не смогла обработать данные")


@app.get("/history")
def history(limit: int = 20):
    db = SessionLocal()
    logs = db.execute(
        select(RequestLog)
        .order_by(RequestLog.id.desc())
        .limit(limit)
    ).scalars().all()
    db.close()

    return [
        {
            "id": log.id,
            "timestamp": log.timestamp.isoformat(),
            "status_code": log.status_code,
            "processing_ms": log.processing_ms,
            "width": log.width,
            "height": log.height,
            "error": log.error
        }
        for log in logs
    ]


@app.get("/stats")
def stats():
    db = SessionLocal()
    try:
        logs = db.execute(select(RequestLog)).scalars().all()
        if not logs:
            return {
                "total": 0,
                "processing_ms": {},
                "images": {}
            }

        times = np.array([l.processing_ms for l in logs], dtype=float)

        widths = np.array([l.width for l in logs if l.width is not None], dtype=float)
        heights = np.array([l.height for l in logs if l.height is not None], dtype=float)

        processing = {
            "mean": float(times.mean()),
            "p50": float(np.percentile(times, 50)),
            "p95": float(np.percentile(times, 95)),
            "p99": float(np.percentile(times, 99)),
        }

        images = {}
        if len(widths) and len(heights):
            images = {
                "count": int(min(len(widths), len(heights))),
                "width": {
                    "mean": float(widths.mean()),
                    "min": int(widths.min()),
                    "max": int(widths.max()),
                    "p50": float(np.percentile(widths, 50)),
                    "p95": float(np.percentile(widths, 95)),
                },
                "height": {
                    "mean": float(heights.mean()),
                    "min": int(heights.min()),
                    "max": int(heights.max()),
                    "p50": float(np.percentile(heights, 50)),
                    "p95": float(np.percentile(heights, 95)),
                },
            }

        return {
            "total": len(logs),
            "processing_ms": processing,
            "images": images
        }
    finally:
        db.close()