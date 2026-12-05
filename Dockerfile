FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH ORT_THREADS=1
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user app.py .
COPY --chown=user model/labels.json model/labels.json
# The 122 MB model is stored on Hugging Face (too big for a plain git clone without LFS).
ADD --chown=user https://huggingface.co/adam69iiu/voicemood-api/resolve/main/model/voice_mood.onnx model/voice_mood.onnx

# Render sets $PORT; default 7860 elsewhere.
CMD uvicorn app:app --host 0.0.0.0 --port ${PORT:-7860}
