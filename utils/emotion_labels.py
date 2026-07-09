"""
Label emosi sesuai urutan output model Emotion FERPlus (pretrained, ONNX Model Zoo).
Model ini punya 8 kelas (FER2013 versi klasik cuma 7, FERPlus menambahkan 'contempt').
"""

EMOTION_LABELS = {
    0: "Neutral",
    1: "Happy",
    2: "Surprise",
    3: "Sad",
    4: "Angry",
    5: "Disgust",
    6: "Fear",
    7: "Contempt",
}

EMOTION_COLORS = {
    0: (200, 200, 200),  # Neutral   -> abu-abu
    1: (0, 255, 255),    # Happy     -> kuning
    2: (0, 165, 255),    # Surprise  -> oranye
    3: (255, 128, 0),    # Sad       -> biru muda
    4: (0, 0, 255),      # Angry     -> merah
    5: (0, 128, 0),      # Disgust   -> hijau tua
    6: (128, 0, 128),    # Fear      -> ungu
    7: (255, 0, 255),    # Contempt  -> magenta
}
