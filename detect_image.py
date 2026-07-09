"""
Deteksi emosi wajah pada satu gambar atau folder gambar, pakai model pretrained.

Contoh pemakaian:
    python detect_image.py --source foto.jpg
    python detect_image.py --source ./folder_foto
"""

import argparse
from pathlib import Path

import cv2

from emotion_detector import EmotionDetector


def main():
    parser = argparse.ArgumentParser(description="Deteksi emosi wajah pada gambar (pretrained)")
    parser.add_argument("--source", required=True, help="Path ke gambar atau folder gambar")
    parser.add_argument("--output", default="output", help="Folder output hasil")
    args = parser.parse_args()

    detector = EmotionDetector()
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    src_path = Path(args.source)
    if src_path.is_dir():
        image_files = [p for p in src_path.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    else:
        image_files = [src_path]

    for img_path in image_files:
        frame = cv2.imread(str(img_path))
        if frame is None:
            print(f"Gagal membaca: {img_path}")
            continue

        results = detector.process_frame(frame)
        frame = detector.draw_results(frame, results)

        save_path = out_dir / img_path.name
        cv2.imwrite(str(save_path), frame)

        print(f"\n{img_path.name}:")
        if not results:
            print("  Tidak ada wajah terdeteksi.")
        for r in results:
            print(f"  - {r['label']} ({r['confidence']:.1%})")

    print(f"\nHasil disimpan di: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
