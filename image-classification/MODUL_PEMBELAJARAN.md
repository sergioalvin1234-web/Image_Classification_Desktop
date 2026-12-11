# Modul Praktikum

## Klasifikasi Gambar dengan TensorFlow dan MobileNetV2

### 1. Identitas Modul

- **Topik:** Klasifikasi gambar berbasis deep learning
- **Proyek:** Image Classification Desktop Application
- **Bahasa pemrograman:** Python
- **Framework utama:** TensorFlow/Keras dan CustomTkinter
- **Waktu yang disarankan:** 3-4 pertemuan, masing-masing 90 menit
- **Bentuk kerja:** Individu atau kelompok kecil

---

## 2. Deskripsi

Modul ini memandu peserta membuat dan menggunakan aplikasi desktop untuk
mengenali kelas sebuah gambar. Model dibangun dengan teknik **transfer
learning** menggunakan MobileNetV2 yang telah dilatih pada ImageNet. Lapisan
dasar MobileNetV2 dibekukan, kemudian ditambahkan lapisan klasifikasi baru yang
disesuaikan dengan kelas pada dataset.

Aplikasi menyediakan dua mode penggunaan:

1. **Mode demo:** aplikasi menggunakan model MobileNetV2 ImageNet apabila
   model hasil training belum tersedia.
2. **Mode custom:** aplikasi menggunakan `image_classifier.keras` dan
   `class_names.json` hasil training dataset sendiri.

---

## 3. Tujuan Pembelajaran

Setelah menyelesaikan modul ini, peserta diharapkan mampu:

1. Menjelaskan konsep klasifikasi gambar dan transfer learning.
2. Menyiapkan dataset berdasarkan struktur folder kelas.
3. Menjalankan dan memahami proses training model Keras.
4. Menjelaskan fungsi augmentasi data, validasi, dan callback training.
5. Menggunakan aplikasi GUI untuk melakukan prediksi gambar.
6. Menilai hasil prediksi melalui confidence score dan akurasi validasi.
7. Mendiagnosis masalah umum pada instalasi, dataset, dan model.

---

## 4. Prasyarat

Peserta sebaiknya telah memahami:

- dasar Python dan penggunaan terminal;
- konsep folder dan file;
- array NumPy secara umum;
- konsep dasar machine learning seperti data training, validasi, loss,
  dan accuracy.

Perangkat yang diperlukan:

- Python 3.8 atau lebih baru;
- pip;
- RAM minimal 8 GB disarankan;
- koneksi internet saat pertama kali mengunduh bobot MobileNetV2;
- GPU bersifat opsional, tetapi dapat mempercepat training.

---

## 5. Struktur Proyek

```text
image-classification/
├── main.py                         # Menjalankan aplikasi GUI
├── requirements.txt                # Daftar dependensi Python
├── app/
│   ├── gui.py                      # Antarmuka desktop
│   ├── classifier.py               # Loading model dan prediksi
│   └── image_utils.py              # Loading dan preprocessing gambar
├── model/
│   ├── train_model.py              # Script training
│   ├── image_classifier.keras      # Dibuat setelah training
│   └── class_names.json            # Dibuat setelah training
├── dataset/
│   ├── train/                      # Data training per kelas
│   └── validation/                 # Data validasi per kelas
└── assets/                         # Asset antarmuka
```

---

## 6. Kegiatan 1: Instalasi dan Verifikasi

### Langkah 1: Buka folder proyek

Buka PowerShell, lalu masuk ke folder proyek:

```powershell
cd "D:\New folder (5)\image-classification"
```

### Langkah 2: Buat virtual environment

Virtual environment menjaga dependensi proyek tetap terpisah dari instalasi
Python lainnya:

```powershell
python -m venv venv
venv\Scripts\activate
```

Jika berhasil, biasanya nama `venv` muncul di awal baris PowerShell.

### Langkah 3: Install dependensi

```powershell
pip install -r requirements.txt
```

Isi `requirements.txt` yang digunakan proyek adalah:

```text
tensorflow>=2.13.0
customtkinter>=5.2.0
opencv-python>=4.8.0
numpy>=1.24.0
pillow>=10.0.0
matplotlib>=3.8.0
```

### Langkah 4: Verifikasi instalasi

```powershell
python -c "import tensorflow, customtkinter, cv2; print('Instalasi berhasil')"
```

Jika perintah tersebut mencetak `Instalasi berhasil`, lingkungan proyek sudah
siap digunakan.

---

## 7. Kegiatan 2: Menyiapkan Dataset

### Langkah 1: Buat folder dataset

Jalankan perintah berikut dari root proyek jika folder belum ada:

```powershell
New-Item -ItemType Directory -Force dataset\train\cat
New-Item -ItemType Directory -Force dataset\train\dog
New-Item -ItemType Directory -Force dataset\validation\cat
New-Item -ItemType Directory -Force dataset\validation\dog
```

### Langkah 2: Masukkan gambar ke folder kelas

Nama folder di dalam `train` dan `validation` menjadi nama kelas. Contoh:

```text
dataset/
├── train/
│   ├── cat/
│   │   ├── cat_001.jpg
│   │   └── cat_002.jpg
│   └── dog/
│       ├── dog_001.jpg
│       └── dog_002.jpg
└── validation/
    ├── cat/
    │   └── cat_101.jpg
    └── dog/
        └── dog_101.jpg
```

Panduan dataset:

- Gunakan minimal dua kelas.
- Siapkan setidaknya 50-100 gambar per kelas untuk percobaan awal.
- Usahakan jumlah gambar antar kelas seimbang.
- Gunakan gambar yang jelas dengan variasi pose, ukuran, dan pencahayaan.
- Pisahkan gambar validasi dari gambar training.
- Gunakan format JPG, JPEG, PNG, BMP, atau WebP.
- Hindari nama kelas yang tidak deskriptif atau mengandung karakter khusus.

### Langkah 3: Periksa jumlah gambar

Perintah berikut membantu menghitung gambar pada setiap folder:

```powershell
Get-ChildItem dataset\train\cat -File | Measure-Object
Get-ChildItem dataset\train\dog -File | Measure-Object
Get-ChildItem dataset\validation\cat -File | Measure-Object
Get-ChildItem dataset\validation\dog -File | Measure-Object
```

Idealnya, setiap kelas memiliki jumlah gambar yang relatif seimbang.

---

## 8. Kegiatan 3: Memahami Proses Training

### Langkah 1: Atur parameter training

Buka `model/train_model.py`. Bagian konfigurasi yang dapat diubah adalah:

```python
IMG_HEIGHT = 224
IMG_WIDTH = 224
BATCH_SIZE = 32
EPOCHS = 50
```

Untuk percobaan awal, `EPOCHS` dapat diubah menjadi 5 atau 10. Setelah alur
berhasil, kembalikan nilainya ke 50 agar model memiliki kesempatan belajar
lebih lama.

### Langkah 2: Pahami pembuatan model

Model proyek menggunakan MobileNetV2 sebagai feature extractor dan menambahkan
lapisan klasifikasi sesuai jumlah kelas dataset:

```python
base_model = MobileNetV2(
  input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
  include_top=False,
  weights="imagenet"
)
base_model.trainable = False

model = models.Sequential([
  base_model,
  layers.GlobalAveragePooling2D(),
  layers.Dense(256, activation="relu"),
  layers.Dropout(0.5),
  layers.Dense(128, activation="relu"),
  layers.Dropout(0.3),
  layers.Dense(num_classes, activation="softmax")
])
```

`num_classes` diambil dari jumlah subfolder kelas. Lapisan terakhir memakai
`softmax` agar menghasilkan probabilitas untuk setiap kelas.

### Langkah 3: Jalankan training

Jalankan training dari root proyek:

```powershell
python model/train_model.py
```

Jangan menutup PowerShell selama proses berlangsung. Pada akhir proses,
periksa apakah muncul pesan `TRAINING COMPLETE`.

Script training menjalankan tahapan berikut:

1. Membaca nama kelas dari subfolder dataset.
2. Memuat gambar dengan ukuran `224 x 224` piksel.
3. Melakukan normalisasi nilai piksel ke rentang `0-1`.
4. Menerapkan augmentasi pada data training berupa rotasi, pergeseran,
   pembalikan horizontal, dan zoom.
5. Memuat MobileNetV2 dengan bobot ImageNet.
6. Membekukan lapisan dasar MobileNetV2.
7. Menambahkan lapisan pooling, dense, dropout, dan output softmax.
8. Melatih model dengan optimizer Adam dan loss categorical crossentropy.
9. Menghentikan training lebih awal apabila validation loss tidak membaik.
10. Menyimpan model terbaik dan nama kelas.

Parameter utama pada `model/train_model.py`:

| Parameter | Nilai awal | Fungsi |
|---|---:|---|
| `IMG_HEIGHT` | 224 | Tinggi input model |
| `IMG_WIDTH` | 224 | Lebar input model |
| `BATCH_SIZE` | 32 | Jumlah gambar per batch |
| `EPOCHS` | 50 | Batas maksimum putaran training |
| `patience` EarlyStopping | 5 | Toleransi sebelum berhenti |

Setelah berhasil, dua file berikut harus muncul:

- `model/image_classifier.keras`
- `model/class_names.json`

Contoh isi `class_names.json`:

```json
[
  "cat",
  "dog"
]
```

File JSON harus memiliki urutan kelas yang sama dengan output model.

---

## 9. Kegiatan 4: Menjalankan Aplikasi

### Langkah 1: Pastikan model tersedia

Periksa file hasil training:

```powershell
Test-Path model\image_classifier.keras
Test-Path model\class_names.json
```

Kedua perintah seharusnya menghasilkan `True`.

### Langkah 2: Jalankan aplikasi

Kode entry point pada `main.py` adalah:

```python
from app.gui import main

if __name__ == "__main__":
  main()
```

Jalankan dari root proyek:

```powershell
python main.py
```

### Langkah 3: Uji klasifikasi melalui GUI

1. Pilih menu **Classify image**.
2. Klik **Browse image**.
3. Pilih file gambar yang didukung.
4. Klik **Classify image**.
5. Amati kelas prediksi, confidence score, dan lima prediksi teratas.

Jika file model custom belum tersedia, aplikasi tetap dapat berjalan dalam mode
demo dengan model MobileNetV2 ImageNet. Untuk memakai kelas dari dataset sendiri,
lakukan training terlebih dahulu lalu jalankan ulang aplikasi.

Saat tombol klasifikasi ditekan, GUI menjalankan alur berikut di
`app/gui.py`:

```python
image_array, original_image = (
  self.image_processor.preprocess_for_model(self.current_image_path)
)
result = self.classifier.predict(image_array)
top_predictions = self.classifier.get_top_predictions(
  image_array,
  top_k=5
)
```

---

## 10. Alur Data Prediksi

```text
File gambar
    -> baca dengan OpenCV
    -> ubah BGR menjadi RGB
    -> resize menjadi 224 x 224
    -> normalisasi ke 0-1
    -> tambah batch dimension
    -> model.predict()
    -> ambil kelas dengan probabilitas terbesar
    -> tampilkan hasil pada GUI
```

Modul `app/image_utils.py` menangani preprocessing, sedangkan
`app/classifier.py` menangani loading model dan pengambilan hasil prediksi.

### Contoh prediksi tanpa GUI

Kode berikut dapat disimpan sebagai file sementara `predict_example.py` di
root proyek untuk memahami cara kerja prediksi secara langsung:

```python
from pathlib import Path

from app.classifier import ImageClassifier
from app.image_utils import ImageProcessor


project_root = Path(__file__).parent
model_path = project_root / "model" / "image_classifier.keras"
class_names_path = project_root / "model" / "class_names.json"
image_path = project_root / "contoh.jpg"

classifier = ImageClassifier()
classifier.load_model(str(model_path), str(class_names_path))

processor = ImageProcessor()
image_array, _ = processor.preprocess_for_model(str(image_path))

result = classifier.predict(image_array)
top_predictions = classifier.get_top_predictions(image_array, top_k=5)

print("Prediksi utama:", result["class_name"])
print("Confidence:", f'{result["confidence_percent"]:.2f}%')
print("Lima prediksi teratas:")
for prediction in top_predictions:
  print(
    prediction["class_name"],
    f'{prediction["confidence_percent"]:.2f}%'
  )
```

Jalankan dengan:

```powershell
python predict_example.py
```

Letakkan `contoh.jpg` di root proyek atau ubah nilai `image_path` sesuai lokasi
file gambar. File contoh ini hanya untuk belajar dan tidak wajib ditambahkan
ke source code utama.

---

## 11. Evaluasi dan Interpretasi

Perhatikan hal-hal berikut saat membaca hasil:

- **Training accuracy** menunjukkan performa pada data yang dipelajari model.
- **Validation accuracy** menunjukkan performa pada data yang tidak digunakan
  langsung untuk memperbarui bobot.
- **Confidence score** adalah tingkat keyakinan model terhadap prediksi, bukan
  jaminan bahwa prediksi tersebut benar.
- Selisih besar antara training accuracy dan validation accuracy dapat menjadi
  tanda overfitting.
- Confidence rendah pada banyak gambar dapat menunjukkan dataset terlalu kecil,
  kelas terlalu mirip, atau gambar uji berbeda dari data training.

Catat hasil berikut pada laporan praktikum:

| Metrik | Hasil |
|---|---|
| Jumlah kelas | |
| Jumlah gambar training | |
| Jumlah gambar validasi | |
| Validation accuracy | |
| Validation loss | |
| Contoh prediksi benar | |
| Contoh prediksi salah | |
| Analisis penyebab | |

---

## 12. Troubleshooting

| Masalah | Solusi |
|---|---|
| `ModuleNotFoundError` | Aktifkan virtual environment dan jalankan `pip install -r requirements.txt`. |
| Dataset tidak ditemukan | Pastikan perintah dijalankan dari root proyek dan folder `dataset/train` tersedia. |
| Tidak ada kelas | Buat subfolder kelas di dalam `dataset/train`, misalnya `cat` dan `dog`. |
| Model tidak ditemukan | Jalankan `python model/train_model.py` terlebih dahulu. |
| Format gambar ditolak | Gunakan JPG, JPEG, PNG, BMP, atau WebP. |
| Training sangat lambat | Gunakan GPU yang sesuai atau kurangi ukuran dataset dan jumlah epoch untuk percobaan. |
| Prediksi buruk | Tambah data yang beragam, seimbangkan jumlah tiap kelas, dan periksa kualitas label. |
| Aplikasi memakai demo model | Pastikan `image_classifier.keras` dan `class_names.json` berada di folder `model`. |

---

## 13. Tugas Praktikum

1. Buat dataset dengan minimal dua kelas dan dokumentasikan sumber gambarnya.
2. Jalankan training dan catat validation accuracy serta validation loss.
3. Uji minimal lima gambar baru melalui aplikasi.
4. Buat tabel berisi prediksi, confidence score, dan hasil benar atau salah.
5. Tambahkan satu kelas baru, ulangi training, lalu bandingkan hasilnya.
6. Jelaskan mengapa kualitas dan keseimbangan dataset memengaruhi prediksi.

### Pertanyaan Refleksi

1. Mengapa MobileNetV2 digunakan sebagai model dasar?
2. Apa manfaat membekukan lapisan dasar saat transfer learning?
3. Apa perbedaan data training dan data validation?
4. Mengapa augmentasi dapat membantu model melakukan generalisasi?
5. Apakah confidence 95% selalu berarti prediksi benar? Jelaskan.

---

## 14. Kriteria Penilaian

| Komponen | Bobot |
|---|---:|
| Instalasi dan struktur dataset | 15% |
| Keberhasilan menjalankan training | 25% |
| Keberhasilan menjalankan aplikasi | 20% |
| Tabel dan analisis hasil prediksi | 20% |
| Jawaban refleksi dan pemahaman konsep | 20% |
| **Total** | **100%** |

---

## 15. Kesimpulan

Pada modul ini peserta telah mempraktikkan seluruh alur klasifikasi gambar,
mulai dari menyiapkan dataset, melatih model transfer learning, menyimpan
model, sampai menggunakan antarmuka desktop untuk melakukan prediksi. Kinerja
aplikasi sangat dipengaruhi oleh kualitas dataset, kesesuaian kelas, dan
keragaman gambar yang digunakan saat training.