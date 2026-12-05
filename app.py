"""VoiceMood API: POST an audio clip, get back eight emotion probabilities.

Same inference as the website's in-browser version (web/js/model.js):
16 kHz mono, 4 s windows with a 2 s hop, zero-mean/unit-variance per window,
softmax per window, averaged.
"""
from __future__ import annotations

import io
import json
import math
import os
import subprocess
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent
INFO = json.loads((ROOT / "model" / "labels.json").read_text())
LABELS: list[str] = INFO["labels"]
SR = 16000
WINDOW = 4 * SR
HOP = 2 * SR
MIN_SECONDS = 0.5
MAX_SECONDS = 30
MAX_BYTES = 10 * 1024 * 1024

options = ort.SessionOptions()
options.intra_op_num_threads = int(os.environ.get("ORT_THREADS", "2"))
options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
session = ort.InferenceSession(str(ROOT / "model" / "voice_mood.onnx"), options, providers=["CPUExecutionProvider"])
INPUT_NAME = session.get_inputs()[0].name

# Comma-separated list of sites allowed to call the API from a browser, e.g.
# "https://my-site.vercel.app,https://mydomain.com". Default "*" allows any site.
origins = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "*").split(",") if o.strip()]

app = FastAPI(title="VoiceMood API", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"], allow_headers=["*"])


def _decode(data: bytes) -> np.ndarray:
    """Return 16 kHz mono float32. WAV/FLAC/OGG/MP3 via libsndfile, anything else (webm, m4a) via ffmpeg."""
    try:
        audio, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        audio = audio.mean(axis=1)
        if rate != SR:
            g = math.gcd(rate, SR)
            audio = resample_poly(audio, SR // g, rate // g).astype(np.float32)
        return audio
    except Exception:
        pass
    try:
        proc = subprocess.run(
            ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", "pipe:0", "-t", str(MAX_SECONDS + 1),
             "-ac", "1", "-ar", str(SR), "-f", "f32le", "pipe:1"],
            input=data, capture_output=True, timeout=30, check=True,
        )
    except (subprocess.SubprocessError, FileNotFoundError):
        raise HTTPException(415, "Couldn't read that audio. Send WAV, MP3, OGG, FLAC or WebM.")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def _window_starts(length: int) -> list[int]:
    if length <= WINDOW:
        return [0]
    starts = list(range(0, length - WINDOW + 1, HOP))
    if starts[-1] + WINDOW < length:
        starts.append(length - WINDOW)
    return starts


def classify(samples: np.ndarray) -> list[dict]:
    totals = np.zeros(len(LABELS), dtype=np.float64)
    starts = _window_starts(len(samples))
    for start in starts:
        w = samples[start:start + WINDOW].astype(np.float32)
        w = (w - w.mean()) / np.sqrt(w.var() + 1e-7)
        logits = session.run(None, {INPUT_NAME: w[None, :]})[0][0].astype(np.float64)
        e = np.exp(logits - logits.max())
        totals += e / e.sum() / len(starts)
    ranked = sorted(zip(LABELS, totals.tolist()), key=lambda x: x[1], reverse=True)
    return [{"label": label, "probability": round(p, 4)} for label, p in ranked]


@app.get("/")
def info():
    return {
        "name": "VoiceMood API",
        "usage": "POST /predict with multipart form field 'file' (an audio clip, 0.5-30 s).",
        "labels": LABELS,
        "test_metrics": INFO.get("test_metrics", {}).get("combined"),
    }


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "File is too large (max 10 MB).")
    if not data:
        raise HTTPException(400, "Empty file.")
    samples = _decode(data)
    if not np.isfinite(samples).all():
        raise HTTPException(400, "The audio contains invalid samples.")
    samples = np.clip(samples[: MAX_SECONDS * SR], -1, 1)
    if len(samples) < MIN_SECONDS * SR:
        raise HTTPException(400, "Clip is too short. Record at least half a second of speech.")
    ranked = classify(samples)
    level = float(np.sqrt(np.mean(samples ** 2)))
    return {
        "label": ranked[0]["label"],
        "confidence": ranked[0]["probability"],
        "ranked": ranked,
        "seconds": round(len(samples) / SR, 2),
        "rms": round(level, 5),
    }
