# Pemilah Sampah – Aplikasi Web Klasifikasi Sampah (CNN)

Aplikasi web untuk menjalankan model hasil notebook `Garbage_Classification_CNN_TrashNet.ipynb`.
Pengguna mengunggah foto, server memprediksi salah satu dari 6 kelas: kardus, kaca, logam, kertas, plastik, sampah lainnya.

## Langkah 1 – Ambil model dari notebook

Notebook sudah memiliki sel penyimpanan (setelah evaluasi MobileNetV2):

```python
model_mobilenet.save("mobilenetv2_garbage.keras")
```

Salin file `mobilenetv2_garbage.keras` yang muncul di folder notebook ke dalam folder `models/`.
Model CNN awal bersifat opsional; jika ingin ikut tersedia, tambahkan `model.save("model_cnn.keras")`
di notebook dan salin juga file-nya ke `models/`:

```
sampah-web/
├── app.py
├── requirements.txt
├── models/
│   ├── mobilenetv2_garbage.keras
│   └── model_cnn.keras        (opsional)
├── static/
└── templates/
```

Aplikasi tetap jalan jika hanya MobileNetV2 yang ada.

## Langkah 2 – Pasang dan jalankan di komputer

Pakai Python dan TensorFlow yang sama dengan yang dipakai menjalankan notebook (TensorFlow 2.21, Python 3.13).

```bash
cd sampah-web
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
python app.py
```

Buka http://127.0.0.1:5000 di browser.

Jika muncul error saat memuat model, pastikan versi TensorFlow sama dengan yang dipakai saat menyimpan model (cek dengan `pip show tensorflow`).

## Cara kerja

1. Browser mengirim gambar ke `POST /api/predict`.
2. Server mengubah gambar ke RGB, resize 128 × 128, dan membagi nilai piksel dengan 255
   (sama persis dengan preprocessing di notebook).
3. Model mengeluarkan probabilitas 6 kelas; kelas tertinggi ditampilkan beserta persentase tiap kelas.

Urutan kelas: `cardboard, glass, metal, paper, plastic, trash` (sama dengan notebook).

## Catatan

- Model MobileNetV2 sudah memiliki lapisan `Rescaling` sendiri, jadi tidak perlu normalisasi tambahan.
- Akurasi pada data uji: CNN awal 66,05%, MobileNetV2 81,58%. Kelas `trash` paling sulit dikenali.
- Foto benda di luar 6 kelas tetap akan diprediksi sebagai salah satu kelas. Aplikasi menampilkan peringatan jika keyakinan di bawah 50%.
