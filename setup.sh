#!/bin/bash
# Run in a PythonAnywhere Bash console:
#   curl -fsSL https://raw.githubusercontent.com/hamashwanii/voicemood-api/main/setup.sh | bash
set -e
PY="${PY:-3.10}"
ME="$(whoami)"
B="https://raw.githubusercontent.com/hamashwanii/voicemood-api/main"
mkdir -p ~/voicemood/model && cd ~/voicemood

echo "1/4 Downloading the API code..."
curl -fsSL "$B/flask_app.py" -o flask_app.py
curl -fsSL "$B/model/labels.json" -o model/labels.json

echo "2/4 Downloading the AI model (122 MB)..."
rm -f model/voice_mood.onnx.tmp
for i in 0 1 2; do curl -fL# "$B/model/voice_mood.onnx.part$i" >> model/voice_mood.onnx.tmp; done
SIZE=$(stat -c %s model/voice_mood.onnx.tmp)
if [ "$SIZE" != "122188068" ]; then echo "Model download incomplete ($SIZE bytes). Run this again."; exit 1; fi
mv model/voice_mood.onnx.tmp model/voice_mood.onnx

echo "3/4 Installing onnxruntime for Python $PY..."
"python$PY" -m pip install --user --no-cache-dir --quiet onnxruntime

echo "4/4 Connecting the web app..."
cat > "/var/www/${ME}_pythonanywhere_com_wsgi.py" <<WSGI
import sys
sys.path.insert(0, "/home/${ME}/voicemood")
from flask_app import app as application
WSGI

"python$PY" -c "import sys; sys.path.insert(0, '/home/${ME}/voicemood'); import flask_app; flask_app.get_session(); print('Model loads OK')"
echo
echo "DONE. Now open the Web tab and click the green Reload button."
echo "Your API: https://${ME}.pythonanywhere.com/predict"
