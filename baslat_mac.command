#!/bin/bash
# Mac / Linux: çift tıkla ya da terminalde ./baslat_mac.command
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  if python3 -c "import torch, gradio, librosa, sklearn, pandas, matplotlib, soundfile" 2>/dev/null; then
    exec python3 app.py
  fi
  echo "İlk çalıştırma: kütüphaneler kuruluyor (internet gerekir)..."
  python3 -m venv .venv && .venv/bin/python -m pip install --upgrade pip && .venv/bin/python -m pip install -r requirements.txt || exit 1
fi
exec .venv/bin/python app.py
