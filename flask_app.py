"""VoiceMood API for PythonAnywhere (Flask / WSGI).

Same inference as render_upload/app.py and web/js/model.js:
16 kHz mono, 4 s windows with a 2 s hop, zero-mean/unit-variance per window,
softmax per window, averaged.

The website converts audio to 16-bit PCM WAV in the browser before sending, so
WAV is decoded with the standard library. Other formats are tried with
soundfile if it happens to be installed.
"""
from __future__ import annotations

import io
import json
import math
import os
import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort
from flask import Flask, jsonify, request

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "model"
INFO = json.loads((MODEL_DIR / "labels.json").read_text())
LABELS: list[str] = INFO["labels"]
SR = 16000
WINDOW = 4 * SR
HOP = 2 * SR
MIN_SECONDS = 0.5
MAX_SECONDS = 30
MAX_BYTES = 10 * 1024 * 1024

# Comma-separated list of sites allowed to call the API, e.g.
# "https://my-site.vercel.app". "*" allows any site.
ALLOWED_ORIGINS = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "*").split(",") if o.strip()]

_session = None


def get_session():
    """Load the model on first use, so the web app starts quickly."""
    global _session
    if _session is None:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        _session = ort.InferenceSession(str(MODEL_DIR / "voice_mood.onnx"), options,
                                        providers=["CPUExecutionProvider"])
    return _session


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_BYTES + 64 * 1024


class BadAudio(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


@app.after_request
def add_cors(response):
    origin = request.headers.get("Origin")
    if "*" in ALLOWED_ORIGINS:
        response.headers["Access-Control-Allow-Origin"] = "*"
    elif origin in ALLOWED_ORIGINS:
        response.headers["Access-Control-Allow-Origin"] = origin
        response.headers["Vary"] = "Origin"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "*"
    return response


@app.errorhandler(BadAudio)
def bad_audio(error: BadAudio):
    return jsonify(detail=error.message), error.status


@app.errorhandler(413)
def too_large(_error):
    return jsonify(detail="File is too large (max 10 MB)."), 413


def _resample(audio: np.ndarray, rate: int) -> np.ndarray:
    if rate == SR:
        return audio
    try:
        from scipy.signal import resample_poly
        g = math.gcd(rate, SR)
        return resample_poly(audio, SR // g, rate // g).astype(np.float32)
    except ImportError:
        n = int(round(len(audio) * SR / rate))
        return np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)


def _decode(data: bytes) -> np.ndarray:
    """Return 16 kHz mono float32."""
    try:
        with wave.open(io.BytesIO(data)) as w:
            width, channels, rate = w.getsampwidth(), w.getnchannels(), w.getframerate()
            raw = w.readframes(min(w.getnframes(), (MAX_SECONDS + 1) * rate))
        if width == 2:
            audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        elif width == 4:
            audio = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
        elif width == 1:
            audio = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        else:
            raise ValueError("unsupported sample width")
        audio = audio.reshape(-1, channels).mean(axis=1)
        return _resample(audio, rate)
    except (wave.Error, EOFError, ValueError):
        pass
    try:
        import soundfile as sf
        audio, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        return _resample(audio.mean(axis=1), rate)
    except Exception:
        raise BadAudio(415, "Couldn't read that audio. Send a WAV file.")


def _window_starts(length: int) -> list[int]:
    if length <= WINDOW:
        return [0]
    starts = list(range(0, length - WINDOW + 1, HOP))
    if starts[-1] + WINDOW < length:
        starts.append(length - WINDOW)
    return starts


def classify(samples: np.ndarray) -> list[dict]:
    session = get_session()
    input_name = session.get_inputs()[0].name
    totals = np.zeros(len(LABELS), dtype=np.float64)
    starts = _window_starts(len(samples))
    for start in starts:
        w = samples[start:start + WINDOW].astype(np.float32)
        w = (w - w.mean()) / np.sqrt(w.var() + 1e-7)
        logits = session.run(None, {input_name: w[None, :]})[0][0].astype(np.float64)
        e = np.exp(logits - logits.max())
        totals += e / e.sum() / len(starts)
    ranked = sorted(zip(LABELS, totals.tolist()), key=lambda x: x[1], reverse=True)
    return [{"label": label, "probability": round(p, 4)} for label, p in ranked]


@app.get("/")
def info():
    return jsonify(
        name="VoiceMood API",
        usage="POST /predict with multipart form field 'file' (a WAV clip, 0.5-30 s).",
        labels=LABELS,
        test_metrics=INFO.get("test_metrics", {}).get("combined"),
    )


@app.get("/health")
def health():
    return jsonify(ok=True)


@app.route("/predict", methods=["POST", "OPTIONS"])
def predict():
    if request.method == "OPTIONS":
        return ("", 204)
    file = request.files.get("file")
    if file is None:
        raise BadAudio(400, "Send the audio as a form field named 'file'.")
    data = file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise BadAudio(413, "File is too large (max 10 MB).")
    if not data:
        raise BadAudio(400, "Empty file.")
    samples = _decode(data)
    if not np.isfinite(samples).all():
        raise BadAudio(400, "The audio contains invalid samples.")
    samples = np.clip(samples[: MAX_SECONDS * SR], -1, 1)
    if len(samples) < MIN_SECONDS * SR:
        raise BadAudio(400, "Clip is too short. Record at least half a second of speech.")
    ranked = classify(samples)
    level = float(np.sqrt(np.mean(samples ** 2)))
    return jsonify(
        label=ranked[0]["label"],
        confidence=ranked[0]["probability"],
        ranked=ranked,
        seconds=round(len(samples) / SR, 2),
        rms=round(level, 5),
    )
