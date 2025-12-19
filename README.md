# BG3 Sentiment Analysis (Steam Reviews)

Klasifikasi sentimen **Positive/Negative** untuk ulasan Steam game **Baldur’s Gate 3 (BG3)**. Project ini menyediakan aplikasi **Streamlit** untuk inference serta notebook untuk training & evaluasi.

Model yang tersedia:

1. **Neural Network (LSTM)**
2. **DistilBERT (Fine-tuning)**
3. **BERT Base (Fine-tuning)**

## Quickstart (Run Aplikasi)

```bash
pip install .
streamlit run src/main.py
```

## Table of Contents

- [Latar Belakang](#latar-belakang)
- [Deskripsi Proyek](#deskripsi-proyek)
- [Struktur Repository](#struktur-repository)
- [Sumber Dataset](#sumber-dataset)
- [Dataset](#dataset)
- [Preprocessing](#preprocessing)
- [Model yang Digunakan](#model-yang-digunakan)
- [Hasil dan Analisis](#hasil-dan-analisis)
- [Visualisasi](#visualisasi)
- [Langkah Instalasi](#langkah-instalasi)
- [Menjalankan Website Secara Lokal](#menjalankan-website-secara-lokal)
- [Notebook Pelatihan & Evaluasi](#notebook-pelatihan--evaluasi)
- [Live Demo (Optional)](#live-demo-optional)
- [Kredit](#kredit)

---

## Latar Belakang

Sentiment analysis pada ulasan pengguna dapat membantu memahami persepsi pemain terhadap kualitas gameplay, cerita, performa, hingga pengalaman umum pada sebuah game. Pada proyek ini, dilakukan klasifikasi sentimen **Positive/Negative** terhadap ulasan Steam untuk **Baldur’s Gate 3 (BG3)**.

### About Baldur's Gate 3

Baldur's Gate 3 adalah game role-playing tahun 2023 yang dikembangkan dan dipublikasikan oleh Larian Studios. Game ini merupakan seri utama ketiga dari Baldur's Gate yang berbasis sistem Dungeons & Dragons. BG3 mendapatkan banyak apresiasi untuk gameplay, narasi, dan kualitas produksinya serta memenangkan beberapa penghargaan Game of the Year.

### About Steam

Steam adalah layanan distribusi digital dan storefront video game yang dikembangkan oleh Valve Corporation. Steam menyediakan fitur seperti update otomatis, matchmaking, komunitas, dan dukungan API Steamworks. Dataset pada proyek ini diperoleh menggunakan Steam API sesuai dokumentasi Steamworks Reviews.

---

## Deskripsi Proyek

Proyek ini membangun **sistem klasifikasi sentimen** untuk ulasan (review) game **Baldur’s Gate 3** dari Steam. Aplikasi berbentuk **website (Streamlit)** yang menerima teks review dan memprediksi sentimen **Positive / Negative** menggunakan 3 pendekatan model:

1. **Neural Network (LSTM)**
2. **DistilBERT (Transfer Learning / Fine-tuning)**
3. **BERT Base (Transfer Learning / Fine-tuning)**

\> Catatan: Repository ini berisi artefak model di folder `model/` dan dataset di `dataset/`. Untuk memenuhi ketentuan tugas, notebook pelatihan & evaluasi model (\*.ipynb) perlu diupload ke repo (lihat bagian **Notebook Pelatihan & Evaluasi**).

---

## Fitur

- Input teks review Steam secara bebas.
- Pilih model prediksi (LSTM / DistilBERT / BERT).
- Menampilkan label sentimen dan *confidence score*.

---

## Struktur Repository

```
dataset/
	BG3_reviews_updated.csv
images/
	bert.png
	distilbert.png
	lstm.png
	confusion-matrix.png
model/
	lstm_model.h5
	tokenizer.pickle
	model_bert_finetuned/
	model_distilbert_finetuned/
src/
	main.py
	UAP_Baldur's_Gate_3_Review_Classification.ipynb
pyproject.toml
README.md
```

---

## Sumber Dataset

Sumber dataset (Kaggle):

- https://www.kaggle.com/code/alperkaraca1/baldur-s-gate-3-review-classification

Cuplikan deskripsi dari sumber dataset (Kaggle):

> **About Dataset**: Dataset berisi sekitar 309.103 Steam user reviews Baldur's Gate 3 yang diupdate sampai 14 Desember 2023. Review mencakup versi early access dan full release. Bahasa review adalah English. Data diperoleh dari Steam API yang dijelaskan pada dokumentasi Steamworks Reviews.

> *May Mystra bless upon you fellow data-wizard.*

Ringkasan informasi dataset (berdasarkan deskripsi pada sumber di atas):

- Dataset berisi sekitar **309.103** ulasan pengguna Steam untuk Baldur’s Gate 3 (update hingga **14 Desember 2023**).
- Ulasan mencakup versi **Early Access** dan versi **Full Release**.
- Bahasa ulasan: **English**.
- Data diperoleh dari Steam API yang dijelaskan pada dokumentasi Steamworks Reviews.

---

## Dataset

Dataset berada di `dataset/BG3_reviews_updated.csv`.

Kolom penting yang digunakan untuk klasifikasi sentimen (berdasarkan header dataset):

- `review`: teks ulasan.
- `voted_up`: label sentimen dari Steam (boolean).
	- `TRUE` \= **Positive**
	- `FALSE` \= **Negative**

Kolom lain yang tersedia (contoh): `recommendationid`, `language`, `timestamp_created`, `votes_up`, dll.

---

## Preprocessing

Preprocessing yang digunakan di **notebook training & evaluasi** dan yang *pasti* terlihat saat **inference** di aplikasi Streamlit:

### Preprocessing Dataset (Notebook)

Berdasarkan notebook `src/UAP_Baldur's_Gate_3_Review_Classification.ipynb`, langkah yang dilakukan:

1. **Load dataset** dari CSV.
2. **Filter bahasa**: hanya mengambil review dengan `language == "english"`.
3. **Membuat label biner**:
	- `label = voted_up.astype(int)` → `1` (Positive) / `0` (Negative)
4. **Seleksi kolom**: hanya menyimpan `review` dan `label`, lalu menghapus data kosong (`dropna`).
5. **Downsampling/Resampling terarah** untuk mengurangi ukuran data dan menjaga rasio kelas:
	- Target total data: `TARGET_TOTAL = 20000`
	- Rasio: `POS_RATIO = 0.88` dan `NEG_RATIO = 0.12`
	- Random sampling dengan `random_state=42`, lalu dataset di-*shuffle*.
6. **Train-test split**:
	- 80% train / 20% test
	- `stratify` pada label
	- `random_state=42`

### 1) LSTM

- Teks diubah menjadi urutan token memakai tokenizer yang disimpan di `model/tokenizer.pickle`.
- Urutan dipadding menggunakan `pad_sequences(..., maxlen=150)` (panjang ini harus konsisten dengan saat training).
- Output model berupa skor probabilitas (threshold 0.5 untuk Positive/Negative).

### 2) DistilBERT & BERT

- Tokenisasi menggunakan tokenizer HuggingFace dengan:
	- `truncation=True`
	- `padding="max_length"`
	- `max_length=128`
- Model mengeluarkan `logits` lalu dikonversi ke probabilitas menggunakan `sigmoid`.

\> Catatan: detail preprocessing training di atas sudah mengikuti notebook yang ada di repo.

---

## Model yang Digunakan

### 1) Neural Network (LSTM)

- Jenis: model deep learning berbasis sequence (LSTM) untuk klasifikasi biner.
- Artefak:
	- Model: `model/lstm_model.h5`
	- Tokenizer: `model/tokenizer.pickle`
- Konfigurasi training (Notebook):
	- Vocabulary: `MAX_NB_WORDS = 20000`
	- Panjang sekuens: `MAX_SEQUENCE_LENGTH = 150`
	- Embedding dim: `EMBEDDING_DIM = 100`
	- Arsitektur: `Embedding → SpatialDropout1D(0.2) → LSTM(100, dropout=0.2, recurrent_dropout=0.2) → Dense(1, sigmoid)`
	- Epoch: `5`, Batch size: `64`, Early stopping: monitor `val_loss` (patience 3)
- Cara kerja ringkas (Inference):
	- Tokenisasi \& padding (maxlen 150) → inferensi → probabilitas (threshold 0.5).

### 2) DistilBERT (Transfer Learning)

- Jenis: fine-tuning `distilbert-base-uncased` untuk klasifikasi sentimen biner.
- Artefak model: `model/model_distilbert_finetuned/` (config, tokenizer, dan bobot).
- Konfigurasi training (Notebook):
	- Tokenisasi: `max_length=128`, `padding='max_length'`, `truncation=True`, memakai `attention_mask`
	- Output: 1 logit (`num_labels=1`) dengan loss `BinaryCrossentropy(from_logits=True)`
	- Optimizer: Adam (`learning_rate=5e-5`)
	- Epoch: `2`, Batch size: `32`
- Trade-off umum: lebih ringan/cepat dibanding BERT Base, dengan performa yang biasanya kompetitif.

### 3) BERT Base (Transfer Learning)

- Jenis: fine-tuning `bert-base-uncased` untuk klasifikasi sentimen biner.
- Artefak model: `model/model_bert_finetuned/` (config, tokenizer, dan bobot).
- Konfigurasi training (Notebook):
	- Tokenisasi: `max_length=128`, `padding='max_length'`, `truncation=True`, memakai `attention_mask`
	- Output: 1 logit (`num_labels=1`) dengan loss `BinaryCrossentropy(from_logits=True)`
	- Optimizer: Adam (`learning_rate=3e-5`)
	- Epoch: `2`, Batch size: `16` (dibuat kecil untuk menghindari keterbatasan RAM)
- Trade-off umum: performa kuat, namun lebih berat dibanding DistilBERT.

---

## Evaluasi & Analisis Perbandingan

Evaluasi dilakukan di notebook `src/UAP_Baldur's_Gate_3_Review_Classification.ipynb` menggunakan:

- `classification_report` (Precision/Recall/F1)
- Accuracy
- Confusion Matrix (untuk ketiga model)

Notebook juga membangun tabel perbandingan metrik dan menyimpannya sebagai `model_comparison.csv`.

Metrik evaluasi yang disarankan untuk klasifikasi biner:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

## Hasil dan Analisis

Berikut hasil evaluasi yang diperoleh (sesuai yang Anda berikan):

| Model | Accuracy | Precision | Recall | F1-Score |
|------|----------|-----------|--------|----------|
| Neural Network (LSTM) | 0.92975 | 0.926740 | 0.92975 | 0.927888 |
| DistilBERT (Pretrained) | 0.94925 | 0.948301 | 0.94925 | 0.948710 |
| BERT Base (Pretrained) | 0.95525 | 0.954372 | 0.95525 | 0.954731 |

### Analisis Perbandingan

- **Performa terbaik (akurasi dan F1-score)** pada eksperimen ini adalah **BERT Base**, diikuti **DistilBERT**, lalu **LSTM**.
- **DistilBERT** memberikan trade-off yang kuat: performa mendekati BERT Base, tetapi umumnya lebih ringan dan lebih cepat saat inference.
- **LSTM** tetap kompetitif (akurasi > 0.92) dengan komputasi yang cenderung lebih hemat dibanding model Transformer, namun sangat bergantung pada kualitas tokenisasi, panjang sekuens, dan representasi embedding.

\> Catatan: untuk analisis yang lebih lengkap, disarankan menambahkan confusion matrix dan contoh error (false positive/false negative) dari masing-masing model.

---

## Visualisasi

Bagian ini menampilkan ringkasan visual dari proses training dan evaluasi model.

### 1) Learning Curve LSTM

![Learning curve LSTM](images/lstm.png)

**Cara baca singkat**:

- Grafik *accuracy* menunjukkan perkembangan akurasi train vs validation per epoch.
- Grafik *loss* menunjukkan error train vs validation; jika train membaik tapi validation memburuk, itu indikasi overfitting.

### 2) Learning Curve DistilBERT

![Learning curve DistilBERT](images/distilbert.png)

**Catatan**: DistilBERT biasanya konvergen lebih cepat dibanding BERT Base karena model lebih ringan; grafik ini membantu melihat apakah fine-tuning sudah stabil (val loss tidak naik tajam).

### 3) Learning Curve BERT Base

![Learning curve BERT Base](images/bert.png)

**Catatan**: BERT Base cenderung lebih berat; perhatikan gap train vs validation untuk memastikan generalisasi tetap baik.

### 4) Confusion Matrix (Perbandingan Model)

![Confusion matrix per model](images/confusion-matrix.png)

**Interpretasi**:

- Sumbu menunjukkan label aktual vs prediksi.
- Nilai diagonal (benar) idealnya besar.
- Sel off-diagonal menunjukkan kesalahan: *false positive* dan *false negative*.
- Membandingkan 3 confusion matrix membantu melihat model mana yang lebih sering “salah jenis” (misalnya terlalu sering memprediksi Positive).

---

## Langkah Instalasi

### Prasyarat

- Python \>= 3.10.11
- OS: Windows/Linux/macOS

Dependensi utama ada di `pyproject.toml`: `streamlit`, `tensorflow`, `tf-keras`, `transformers`, `numpy`, `pandas`.

### Instalasi (Windows / PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install .
```

Jika PowerShell memblokir aktivasi venv:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

### Instalasi (Alternatif dengan uv)

```bash
uv venv
uv pip install .
```

---

## Menjalankan Website Secara Lokal

\> Catatan kompatibilitas Keras: Aplikasi mengatur `TF_USE_LEGACY_KERAS=1` di awal program agar pemuatan model `*.h5` lebih kompatibel.

Jalankan aplikasi Streamlit:

```bash
streamlit run src/main.py
```

Setelah berjalan, buka URL yang muncul di terminal (biasanya `http://localhost:8501`).

---

## Notebook Pelatihan & Evaluasi

Notebook training & evaluasi ada di `src/UAP_Baldur's_Gate_3_Review_Classification.ipynb`.

Catatan kecil agar notebook mudah direproduksi:

- Dataset pada repo ada di `dataset/BG3_reviews_updated.csv`.
- Jika di notebook masih memanggil `pd.read_csv('BG3_reviews_updated.csv')`, ubah menjadi `pd.read_csv('dataset/BG3_reviews_updated.csv')` atau jalankan notebook dengan working directory yang sesuai.

Output penting yang dihasilkan notebook:

- Model LSTM + tokenizer (mis. `model/lstm_model.h5`, `model/tokenizer.pickle`)
- Model fine-tuned Transformers (mis. `model/model_distilbert_finetuned/`, `model/model_bert_finetuned/`)
- Evaluasi + tabel perbandingan metrik (`model_comparison.csv`)


## Live Demo (Optional)

- Link: *(isi jika sudah dideploy, mis. Streamlit Community Cloud / Hugging Face Spaces)*

---

## Kredit

- Dataset: Steam reviews BG3 (lihat file `dataset/BG3_reviews_updated.csv`)
- Framework: Streamlit, TensorFlow/Keras, HuggingFace Transformers

