
<div align="center">

# ⚔️ Baldur's Gate 3: Steam Reviews Sentiment Analysis

![Baldur's Gate 3 cover](images/baldurs-gate-3.avif)

<p align="center">
  <b>"Roll The Dice for Insight."</b>
</p>

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-LSTM-orange?logo=tensorflow&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-LSTM-EE4C2C?logo=pytorch&logoColor=white)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-yellow?logo=huggingface&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

[🎮 Live Demo](https://baldur-s-gate-3-review-classification-5durwirreptsbvnuge2lou.streamlit.app/) • [📓 Notebook Pelatihan](src/UAP_Baldur's_Gate_3_Review_Classification.ipynb) • [🐞 Report Bug](https://github.com/username/repo/issues)

</div>

---

## 📖 Daftar Isi

- [📍 Ringkasan Proyek](#-ringkasan-proyek)
- [🗺️ Latar Belakang](#-latar-belakang)
- [📂 Struktur Repository](#-struktur-repository)
- [📜 Sumber & Detail Dataset](#-sumber--detail-dataset)
- [⚙️ Preprocessing Data](#-preprocessing-data)
- [🧠 Arsitektur Model](#-arsitektur-model)
- [📊 Hasil & Analisis](#-hasil--analisis)
- [📈 Visualisasi Performa](#-visualisasi-performa)
- [🛠️ Instalasi & Setup](#-instalasi--setup)
- [🚀 Menjalankan Aplikasi](#-menjalankan-aplikasi)
- [🙌 Kredit](#-kredit)

---

## 📍 Ringkasan Proyek

Repository ini menyediakan solusi *end-to-end* untuk analisis sentimen ulasan game **Baldur's Gate 3** di Steam. Proyek ini mencakup:

1.  **Aplikasi Web (Streamlit)**: Antarmuka interaktif untuk inferensi (pilih model → input review → prediksi).
2.  **Notebook Eksperimen**: Kode lengkap untuk *data loading*, *cleaning*, training, evaluasi, dan visualisasi.
3.  **Artefak Model**: Model Deep Learning dan Transformer siap pakai di folder `model/`.

### 🤖 Model Tersedia
Kami menyediakan 4 pendekatan model untuk dibandingkan:
1.  **Neural Network (LSTM - TensorFlow/Keras)**
2.  **Neural Network (LSTM - PyTorch)**
3.  **DistilBERT (Fine-tuning)**
4.  **BERT Base (Fine-tuning)**

### ⚡ Quickstart (Tanpa Setup)
Langsung coba aplikasi tanpa instalasi melalui link berikut:
> **[Live Demo: Streamlit Cloud](https://baldur-s-gate-3-review-classification-5durwirreptsbvnuge2lou.streamlit.app/)**

---

## 🗺️ Latar Belakang

Sentiment analysis pada ulasan pengguna sangat krusial untuk memahami persepsi pemain terhadap aspek gameplay, cerita, performa, dan pengalaman umum. Proyek ini mengklasifikasikan ulasan menjadi **Positive** atau **Negative**.

### 🎲 About Baldur's Gate 3
Baldur's Gate 3 adalah RPG tahun 2023 oleh Larian Studios berbasis sistem *Dungeons & Dragons*. Game ini memenangkan banyak penghargaan *Game of the Year* berkat narasi yang mendalam dan kebebasan gameplay yang luar biasa.

### 🛍️ About Steam Reviews
Data diambil dari Steam, platform distribusi digital terbesar milik Valve. Menggunakan Steam API (Steamworks), dataset ini mencerminkan opini nyata dari komunitas pemain, baik dari fase *Early Access* maupun *Full Release*.

---

## 📂 Struktur Repository

Berikut adalah peta folder untuk mempermudah navigasi Anda:

```bash
├── 📁 dataset/                   # Tempat penyimpanan data mentah
│   └── BG3_reviews_updated.csv   # File CSV utama
├── 📁 images/                    # Aset visual (grafik loss, confusion matrix, dll)
│   ├── bert.png
│   ├── cmatrix-bert.png
│   ├── ... (dan gambar lainnya)
├── 📁 model/                     # Artefak model & tokenizer
│   ├── lstm_model.keras          # Model TF/Keras
│   ├── tokenizer.pickle          # Tokenizer untuk TF
│   ├── pytorch_lstm_model.pth    # Bobot Model PyTorch
│   ├── pytorch_vocab.pkl         # Vocab mapping PyTorch
│   ├── model_bert_finetuned/     # Folder model BERT (config + weights)
│   └── model_distilbert_finetuned/
├── 📁 src/                       # Source code utama
│   ├── main.py                   # Script aplikasi Streamlit
│   └── UAP_....ipynb             # Notebook Jupyter Training & Evaluasi
├── pyproject.toml                # Manajemen dependensi
└── README.md                     # Dokumentasi proyek
```

---

## 📜 Sumber & Detail Dataset

### Referensi
Dataset diperoleh dari Kaggle:
> [**Baldur's Gate 3 Review Classification**](https://www.kaggle.com/code/alperkaraca1/baldur-s-gate-3-review-classification)

### Statistik Dataset
Berdasarkan deskripsi sumber, dataset ini memiliki karakteristik berikut:
*   **Total Data:** ± 309.103 ulasan pengguna.
*   **Rentang Waktu:** Update hingga 14 Desember 2023 (Early Access + Full Release).
*   **Bahasa:** English.
*   **Sumber:** Steam API (Steamworks Reviews).

### Kolom Penting
Untuk keperluan klasifikasi, kami hanya menggunakan kolom berikut dari `dataset/BG3_reviews_updated.csv`:

| Nama Kolom | Deskripsi | Konversi Label |
| :--- | :--- | :--- |
| `review` | Teks ulasan pengguna | Input Teks (X) |
| `voted_up` | Label sentimen dari Steam | `TRUE` = **Positive** (1)<br>`FALSE` = **Negative** (0) |

---

## ⚙️ Preprocessing Data

Langkah-langkah pembersihan dan persiapan data yang dilakukan di notebook (`src/UAP...ipynb`) serta diimplementasikan pada aplikasi saat inference:

### 1. Preprocessing Dataset (Training)
1.  **Filter Bahasa**: Hanya mengambil data dengan `language == "english"`.
2.  **Label Encoding**: Mengubah `voted_up` menjadi integer (`1` untuk Positif, `0` untuk Negatif).
3.  **Handling Missing Value**: Menghapus baris kosong (`dropna`).
4.  **Resampling (Balancing)**:
    *   Target total: `20.000` data.
    *   Proporsi: `POS_RATIO = 0.88`, `NEG_RATIO = 0.12` (Menjaga distribusi asli namun diperkecil agar training efisien).
    *   Dilakukan dengan `random_state=42`.
5.  **Splitting**: 80% Train, 20% Test (Stratified).

### 2. Preprocessing Model Specific (Inference)

| Model | Teknik Preprocessing | Detail Parameter |
| :--- | :--- | :--- |
| **LSTM (TF)** | Tokenizer + Padding | `MAX_NB_WORDS=20000`, `maxlen=150` |
| **LSTM (PyTorch)** | Custom Regex + Vocab Map | Lowercase, remove non-alpha, `max_len=150` |
| **Transformers** | HF Tokenizer | `truncation=True`, `padding="max_length"`, `max_length=128` |

---

## 🧠 Arsitektur Model

Penjelasan mendalam mengenai konfigurasi model yang digunakan dalam proyek ini:

### 1️⃣ Neural Network (LSTM - TensorFlow/Keras)
*   **Tipe:** Sequential Deep Learning.
*   **Arsitektur:** `Embedding` → `SpatialDropout1D(0.2)` → `LSTM(100 units)` → `Dense(Sigmoid)`.
*   **Config:** Epoch 5, Batch 64, Early Stopping (monitor `val_loss`).
*   **Artefak:** `model/lstm_model.keras` & `model/tokenizer.pickle`.

### 2️⃣ Neural Network (LSTM - PyTorch)
*   **Tipe:** Custom LSTM Classifier.
*   **Pipeline:** Implementasi manual untuk *Vocabulary Mapping* dan *Training Loop* menggunakan PyTorch.
*   **Artefak:** `model/pytorch_lstm_model.pth`.

### 3️⃣ DistilBERT (Fine-tuning)
*   **Base Model:** `distilbert-base-uncased`.
*   **Kelebihan:** Lebih ringan (40% lebih kecil dari BERT), lebih cepat, namun performa tetap 97% dari BERT.
*   **Training:** Learning rate `5e-5`, Batch size `32`, Epoch `2`.

### 4️⃣ BERT Base (Fine-tuning)
*   **Base Model:** `bert-base-uncased`.
*   **Kelebihan:** Standar emas untuk pemahaman konteks dua arah (*bidirectional*).
*   **Training:** Learning rate `3e-5`, Batch size `16` (hemat RAM), Epoch `2`.

---

## 📊 Hasil & Analisis

Evaluasi dilakukan menggunakan metrik Accuracy, Precision, Recall, dan F1-Score. Berikut adalah tabel perbandingan performa pada data uji (Test Set):

### Hasil Akhir

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **BERT Base** | **0.9552** | **0.9543** | 0.9552 | 0.9547 |
| DistilBERT | 0.9492 | 0.9483 | 0.9492 | 0.9487 |
| LSTM (TensorFlow) | 0.9232 | 0.9521 | 0.9610 | **0.9565** |
| LSTM (PyTorch) | 0.9130 | 0.9403 | **0.9622** | 0.9511 |

### 💡 Analisis Singkat
1.  **Transformer Supremacy**: **BERT Base** dan **DistilBERT** mendominasi metrik akurasi dan F1-Score, menunjukkan kemampuan model *Pre-trained* dalam memahami nuansa bahasa yang kompleks.
2.  **Efisiensi DistilBERT**: Hanya terpaut **~0.6%** akurasi dari BERT Base, menjadikannya pilihan terbaik untuk *deployment* dengan resource terbatas.
3.  **Performa LSTM**: Meskipun model klasik, LSTM (TF) masih mencapai akurasi **>92%**. LSTM PyTorch memiliki Recall tertinggi (0.978), artinya sangat sensitif mendeteksi kelas Positif, namun sedikit lemah di Precision.

---

## 📈 Visualisasi Performa

Berikut adalah grafik proses pelatihan (*Learning Curve*) dan matriks kebingungan (*Confusion Matrix*) untuk analisis error.

### 1. Learning Curves (Training vs Validation)
Grafik ini menunjukkan apakah model mengalami *overfitting* atau *underfitting*.

| LSTM (TensorFlow) | LSTM (PyTorch) |
| :---: | :---: |
| ![LC TF](images/lstm-tf.png) | ![LC Torch](images/lstm-pt.png) |

| DistilBERT | BERT Base |
| :---: | :---: |
| ![LC Distil](images/distilbert.png) | ![LC BERT](images/bert.png) |

### 2. Confusion Matrices
Melihat detail kesalahan prediksi (*False Positive* vs *False Negative*).

| LSTM (TensorFlow) | LSTM (PyTorch) |
| :---: | :---: |
| ![CM TF](images/cmatrix-lstm-tf.png) | ![CM Torch](images/cmatrix-lstm-pt.png) |

| DistilBERT | BERT Base |
| :---: | :---: |
| ![CM Distil](images/cmatrix-distilbert.png) | ![CM BERT](images/cmatrix-bert.png) |

---

## 🛠️ Instalasi & Setup

Ikuti langkah ini untuk menjalankan proyek di komputer lokal Anda.

### Prasyarat
*   Python >= 3.10.11
*   OS: Windows, Linux, atau macOS

### 1. Clone & Environment
```bash
# Clone repository
git clone https://github.com/reddishowo/baldur-s-gate-3-review-classification.git
cd repo-anda

# Buat Virtual Environment (Windows)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Buat Virtual Environment (Mac/Linux)
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install Dependensi
Pilih salah satu metode:
```bash
# Metode Standar
pip install --upgrade pip
pip install .

# Metode Alternatif (jika menggunakan uv)
uv venv
uv pip install .
```
*Dependensi utama: `streamlit`, `tensorflow`, `torch`, `transformers`, `pandas`.*

---

## 🚀 Menjalankan Aplikasi

Setelah instalasi selesai, jalankan perintah berikut untuk membuka antarmuka Streamlit:

```bash
streamlit run src/main.py
```

Tunggu beberapa saat hingga browser terbuka otomatis di alamat:
`http://localhost:8501`

> **Catatan Kompatibilitas:** Aplikasi secara otomatis mengatur `TF_USE_LEGACY_KERAS=1` untuk memastikan model `.h5` atau `.keras` lama dapat dimuat dengan lancar di versi TensorFlow terbaru.

---

## 🙌 Kredit

Proyek ini tidak mungkin terwujud tanpa sumber daya luar biasa berikut:

*   **Dataset**: [Kaggle - Baldur's Gate 3 Review Classification](https://www.kaggle.com/code/alperkaraca1/baldur-s-gate-3-review-classification) oleh Alper Karaca.
*   **Game**: Larian Studios (Baldur's Gate 3).
*   **Frameworks**:
    *   [Streamlit](https://streamlit.io/)
    *   [HuggingFace Transformers](https://huggingface.co/)
    *   [TensorFlow](https://www.tensorflow.org/) & [PyTorch](https://pytorch.org/)

---

<p align="center">
  <i>"May Mystra bless upon you, fellow data-wizard."</i> 🧙‍♂️
</p>
