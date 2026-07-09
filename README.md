# Deteksi Emosi Wajah — TANPA Dataset & TANPA Training

Versi proyek ini pakai model emosi yang **sudah dilatih sebelumnya (pretrained)**
oleh tim Microsoft Research (model *Emotion FERPlus*, format ONNX). Jadi kamu
**tidak perlu**:
- ❌ Download dataset FER2013
- ❌ Konversi dataset
- ❌ Training berjam-jam/berhari-hari

Tinggal download model (~35MB, sekali saja), lalu langsung jalan.

## Struktur Proyek

```
emotion-detection-pretrained/
├── requirements.txt
├── download_model.py       # download model pretrained (sekali jalan)
├── emotion_detector.py     # modul inti: deteksi wajah + klasifikasi emosi
├── detect_webcam.py        # real-time via webcam
├── detect_image.py         # inferensi pada gambar/folder gambar
├── models/                 # model .onnx tersimpan di sini
└── utils/
    └── emotion_labels.py
```

## 1. Instalasi

```bash
python -m venv venv
venv\Scripts\Activate.ps1        # Windows PowerShell
# source venv/bin/activate       # Mac/Linux

pip install -r requirements.txt
```

## 2. Download model pretrained (sekali saja)

```bash
python download_model.py
```

Kalau download otomatis gagal (misal karena firewall/jaringan kampus),
script akan kasih link manual untuk didownload lewat browser — tinggal
taruh file `.onnx`-nya ke folder `models/`.

## 3. Langsung jalankan

**Real-time via webcam:**
```bash
python detect_webcam.py
```
Tekan `q` untuk keluar.

**Pada gambar:**
```bash
python detect_image.py --source foto.jpg
```

Hasilnya langsung muncul di layar (webcam) atau tersimpan di folder `output/`
(untuk gambar), lengkap dengan bounding box wajah dan label emosi.

## Kelas Emosi yang Dideteksi

Model ini mendeteksi 8 emosi (FERPlus punya 1 kelas tambahan dibanding
FER2013 klasik):

| Kelas | Keterangan |
|---|---|
| Neutral | Ekspresi netral |
| Happy | Senang/tersenyum |
| Surprise | Terkejut |
| Sad | Sedih |
| Angry | Marah |
| Disgust | Jijik |
| Fear | Takut |
| Contempt | Meremehkan/mencibir |

## Kelebihan & Keterbatasan

**Kelebihan:**
- Langsung jalan tanpa training, cocok untuk demo cepat atau baseline
- Ringan, jalan lancar di CPU (nggak butuh GPU)
- Model teruji, dipakai di banyak riset dan produk (termasuk beberapa fitur
  Microsoft)

**Keterbatasan:**
- Akurasinya sudah "given" — tidak bisa disesuaikan dengan data spesifik
  kamu tanpa training ulang
- Deteksi wajah pakai Haar Cascade (klasik), kurang akurat dibanding
  detector modern kalau wajah miring/pencahayaan buruk
- Kalau untuk skripsi/riset yang perlu kontribusi ilmiah (misal
  "membandingkan performa model X vs Y", atau "fine-tuning model pada
  dataset custom"), pendekatan ini kurang cocok karena tidak ada proses
  training yang bisa dianalisis/dievaluasi

## Kalau Nanti Butuh Training Sendiri

Proyek satunya (`yolo8-emotion-detection`) tetap tersedia kalau suatu saat
kamu punya akses ke GPU (Google Colab gratis juga bisa) dan mau training
model YOLOv8 sendiri dari dataset FER2013 — hasilnya bisa lebih relevan
untuk kebutuhan akademik seperti skripsi karena ada proses eksperimen dan
evaluasi yang bisa dijelaskan metodologinya.
