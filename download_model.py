"""
Download model pretrained Emotion FERPlus (format ONNX) ke folder models/.
Model ini sudah dilatih sebelumnya oleh Microsoft di dataset FER+ -- tidak perlu
training/dataset sendiri lagi.

Jalankan sekali saja:
    python download_model.py
"""

import os
import sys
import requests

MODEL_URL = "https://huggingface.co/onnxmodelzoo/emotion-ferplus-8/resolve/main/emotion-ferplus-8.onnx"
MODEL_PATH = os.path.join("models", "emotion-ferplus-8.onnx")


def download():
    os.makedirs("models", exist_ok=True)

    if os.path.exists(MODEL_PATH) and os.path.getsize(MODEL_PATH) > 1_000_000:
        print(f"Model sudah ada di {MODEL_PATH}, skip download.")
        return

    print("Mendownload model emosi pretrained (~35MB)...")
    try:
        resp = requests.get(MODEL_URL, stream=True, timeout=60)
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        downloaded = 0

        with open(MODEL_PATH, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)
                downloaded += len(chunk)
                if total:
                    pct = downloaded / total * 100
                    print(f"\r  {pct:5.1f}% ({downloaded/1_000_000:.1f}MB / {total/1_000_000:.1f}MB)", end="")
        print("\nDownload selesai:", MODEL_PATH)

    except Exception as e:
        print(f"\nGagal download otomatis: {e}")
        print("\nDownload manual saja lewat browser dari salah satu link berikut,")
        print(f"lalu taruh filenya di: {os.path.abspath(MODEL_PATH)}")
        print("  1. https://huggingface.co/onnxmodelzoo/emotion-ferplus-8/blob/main/emotion-ferplus-8.onnx")
        print("  2. https://github.com/onnx/models/raw/main/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx")
        sys.exit(1)


if __name__ == "__main__":
    download()
