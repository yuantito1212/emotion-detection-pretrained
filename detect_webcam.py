"""
Deteksi emosi wajah real-time via webcam, langsung pakai model pretrained.
Tidak perlu training atau dataset sama sekali.

Jalankan:
    python detect_webcam.py

Tekan 'q' untuk keluar.
"""

import time
import cv2

from emotion_detector import EmotionDetector


def main():
    detector = EmotionDetector()
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Tidak bisa membuka kamera. Cek index kamera atau koneksi device.")
        return

    prev_time = time.time()
    print("Menjalankan deteksi emosi real-time... tekan 'q' untuk keluar.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Gagal membaca frame dari kamera.")
            break

        results = detector.process_frame(frame)
        frame = detector.draw_results(frame, results)

        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if curr_time != prev_time else 0
        prev_time = curr_time
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow("Deteksi Emosi Wajah (Pretrained - Tanpa Training)", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
