"""
Modul inti: deteksi wajah (Haar Cascade) + klasifikasi emosi (ONNX pretrained).
Tidak butuh training maupun dataset -- keduanya pakai model yang sudah jadi.
"""

import os
import cv2
import numpy as np

from utils.emotion_labels import EMOTION_LABELS, EMOTION_COLORS

MODEL_PATH = os.path.join("models", "emotion-ferplus-8.onnx")


class EmotionDetector:
    def __init__(self, model_path: str = MODEL_PATH):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model tidak ditemukan di '{model_path}'.\n"
                f"Jalankan dulu: python download_model.py"
            )

        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        self.emotion_net = cv2.dnn.readNetFromONNX(model_path)

    def detect_faces(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48)
        )
        return faces, gray

    def predict_emotion(self, gray_face):
        """gray_face: crop wajah grayscale (ukuran berapa saja, akan di-resize otomatis)."""
        face_resized = cv2.resize(gray_face, (64, 64))
        blob = face_resized.reshape(1, 1, 64, 64).astype(np.float32)

        self.emotion_net.setInput(blob)
        output = self.emotion_net.forward()[0]

        # softmax manual biar hasilnya berupa probabilitas
        exp_scores = np.exp(output - np.max(output))
        probs = exp_scores / exp_scores.sum()

        cls_id = int(np.argmax(probs))
        confidence = float(probs[cls_id])
        return cls_id, confidence

    def process_frame(self, frame):
        """Deteksi semua wajah di frame, kembalikan list hasil (bbox, label, confidence, warna)."""
        faces, gray = self.detect_faces(frame)
        results = []

        for (x, y, w, h) in faces:
            face_crop = gray[y:y + h, x:x + w]
            cls_id, confidence = self.predict_emotion(face_crop)
            label = EMOTION_LABELS.get(cls_id, "Unknown")
            color = EMOTION_COLORS.get(cls_id, (255, 255, 255))
            results.append({
                "bbox": (x, y, w, h),
                "label": label,
                "confidence": confidence,
                "color": color,
            })

        return results

    @staticmethod
    def draw_results(frame, results):
        for r in results:
            x, y, w, h = r["bbox"]
            text = f"{r['label']} {r['confidence']:.0%}"
            color = r["color"]

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x, y - th - 8), (x + tw + 4, y), color, -1)
            cv2.putText(frame, text, (x + 2, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        return frame
