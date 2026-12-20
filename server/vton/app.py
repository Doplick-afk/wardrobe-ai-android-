"""WARDROBE AI virtual try-on inference service.

User photos are decoded in memory and are not written to disk by this service.
The service only supports parser-free FASHN inference: segmentation-free person
input plus isolated flat-lay garment images.
"""
from __future__ import annotations

import io
import os
import threading
from contextlib import asynccontextmanager
from typing import Literal

import torch
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import Response
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_IMAGE_BYTES = int(os.getenv("MAX_IMAGE_BYTES", str(12 * 1024 * 1024)))
API_KEY = os.getenv("WARDROBE_VTON_API_KEY", "")
WEIGHTS_DIR = os.getenv("FASHN_WEIGHTS_DIR", "/opt/weights")
DEVICE = os.getenv("FASHN_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
pipeline = None
gpu_lock = threading.Lock()


def _load_image(raw: bytes) -> Image.Image:
    if not raw or len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image is empty or exceeds the 12 MB limit.")
    try:
        image = Image.open(io.BytesIO(raw))
        image = ImageOps.exif_transpose(image).convert("RGB")
        if image.width < 128 or image.height < 128:
            raise HTTPException(status_code=422, detail="Image must be at least 128×128 pixels.")
        if image.width * image.height > 25_000_000:
            raise HTTPException(status_code=413, detail="Image dimensions are too large.")
        return image
    except UnidentifiedImageError as exc:
        raise HTTPException(status_code=415, detail="Unsupported image format.") from exc


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline
    from fashn_vton import TryOnPipeline
    pipeline = TryOnPipeline(weights_dir=WEIGHTS_DIR, device=DEVICE)
    yield
    pipeline = None


app = FastAPI(title="WARDROBE AI VTON", version="0.1.0", lifespan=lifespan)
allowed_origins = [x.strip() for x in os.getenv("WARDROBE_ALLOWED_ORIGINS", "*").split(",") if x.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-API-Key"],
)


def _authorize(api_key: str | None) -> None:
    if not API_KEY:
        raise HTTPException(status_code=503, detail="Inference API key is not configured.")
    if api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key.")


@app.get("/health")
def health():
    return {
        "status": "ready" if pipeline is not None else "starting",
        "model": "FASHN VTON 1.5",
        "device": DEVICE,
        "parser": "excluded",
        "mode": "segmentation-free + flat-lay",
    }


@app.post("/v1/try-on")
async def try_on(
    person: UploadFile = File(...),
    garment: UploadFile = File(...),
    category: Literal["tops", "bottoms", "one-pieces"] = Form(...),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
):
    _authorize(x_api_key)
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Model is still loading.")

    person_image = _load_image(await person.read())
    garment_image = _load_image(await garment.read())

    # FASHN v1.5 inference is maskless. Flat-lay is mandatory to avoid the
    # non-commercial parser dependency used for parsing model-worn garment photos.
    try:
        with gpu_lock, torch.inference_mode():
            result = pipeline(
                person_image=person_image,
                garment_image=garment_image,
                category=category,
                garment_photo_type="flat-lay",
                num_samples=1,
                num_timesteps=int(os.getenv("FASHN_STEPS", "30")),
                segmentation_free=True,
            )
        output = io.BytesIO()
        result.images[0].save(output, format="PNG", optimize=True)
        return Response(
            content=output.getvalue(),
            media_type="image/png",
            headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
        )
    except HTTPException:
        raise
    except Exception as exc:
        # Avoid returning stack traces or user image data to clients.
        raise HTTPException(status_code=500, detail=f"Try-on inference failed: {type(exc).__name__}.") from exc
