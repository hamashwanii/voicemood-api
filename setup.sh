#!/bin/bash
# Run in a PythonAnywhere Bash console:
#   curl -fsSL https://raw.githubusercontent.com/hamashwanii/voicemood-api/main/setup.sh | bash
# Installs the full (uncompressed, float32) trained model.
set -e
PY="${PY:-3.10}"
ME="$(whoami)"
B="https://raw.githubusercontent.com/hamashwanii/voicemood-api/main"
PARTS=10
FULL_SIZE=378555115
mkdir -p ~/voicemood/model && cd ~/voicemood

echo "1/4 Downloading the API code..."
curl -fsSL "$B/flask_app.py" -o flask_app.py
curl -fsSL "$B/model/labels.json" -o model/labels.json

echo "2/4 Downloading the full AI model (379 MB, a few minutes)..."
# Free space first: the free account has 512 MB in total.
rm -f model/voice_mood.onnx model/voice_mood.onnx.tmp
rm -rf ~/.cache/pip
for i in $(seq 0 $((PARTS - 1))); do
  echo "   piece $((i + 1)) of $PARTS"
  curl -fsSL "$B/model/voice_mood_full.onnx.part$i" >> model/voice_mood.onnx.tmp
done
SIZE=$(stat -c %s model/voice_mood.onnx.tmp)
if [ "$SIZE" != "$FULL_SIZE" ]; then
  echo "Model download incomplete ($SIZE of $FULL_SIZE bytes)."
  echo "If it says 'Disk quota exceeded', send this to Claude:"; du -sh ~ 2>/dev/null
  exit 1
fi
mv model/voice_mood.onnx.tmp model/voice_mood.onnx

echo "3/4 Installing onnxruntime for Python $PY..."
"python$PY" -m pip install --user --no-cache-dir --quiet onnxruntime

echo "4/4 Connecting the web app..."
cat > "/var/www/${ME}_pythonanywhere_com_wsgi.py" <<WSGI
import sys
sys.path.insert(0, "/home/${ME}/voicemood")
from flask_app import app as application
WSGI

"python$PY" -c "import sys; sys.path.insert(0, '/home/${ME}/voicemood'); import flask_app; flask_app.get_session(); print('Full model loads OK')"
echo "Disk used: $(du -sh ~ 2>/dev/null | cut -f1) of 512M"
echo
echo "DONE. Now open the Web tab and click the green Reload button."
echo "Your API: https://${ME}.pythonanywhere.com/predict"
