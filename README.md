---
license: cc-by-nc-sa-4.0
base_model: facebook/wav2vec2-base
pipeline_tag: audio-classification
library_name: onnx
tags:
- speech-emotion-recognition
- onnx
---

# VoiceMood

Speech-emotion recognition: wav2vec2-base fine-tuned on RAVDESS + CREMA-D, exported to int8 ONNX (122 MB).
Eight labels: neutral, calm, happy, sad, angry, fearful, disgust, surprised.
Held-out-speaker test accuracy: 71.7% (1,917 clips).

This repo also contains a ready-to-deploy API (`app.py` + `Dockerfile`).

## API

```bash
curl -X POST -F "file=@clip.wav" https://YOUR-API-HOST/predict
```

```json
{"label": "happy", "confidence": 0.81, "ranked": [{"label": "happy", "probability": 0.81}], "seconds": 3.2, "rms": 0.07}
```

Accepts WAV, MP3, OGG, FLAC, WebM; 0.5–30 seconds; max 10 MB.
Set the `ALLOWED_ORIGINS` environment variable (comma-separated) to restrict which websites may call it.

Trained on acted English speech; results estimate vocal expression, not what someone actually feels.
Training data: RAVDESS (CC BY-NC-SA 4.0), CREMA-D (ODbL 1.0) — non-commercial use.
