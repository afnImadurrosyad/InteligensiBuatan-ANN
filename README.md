# Tugas Besar UAS - Inteligensi Buatan RD

Implementasi **Artificial Neural Network (ANN)** untuk klasifikasi menggunakan dua dataset dari UCI Machine Learning Repository.

| Notebook | Dataset | Jenis masalah | Library |
|---|---|---|---|
| `ModelANN_DryBean.ipynb` | Dry Bean (UCI ID 602) | Multi-class (7 kelas) | scikit-learn `MLPClassifier` |
| `ModelANN_CDC.ipynb` | CDC Diabetes Health Indicators (UCI ID 891) | Binary | scikit-learn `MLPClassifier` |
| `ModelANN_PyTorch_CDC.ipynb` | CDC Diabetes Health Indicators (UCI ID 891) | Binary | PyTorch (`nn.Module`, tanpa `MLPClassifier`) |

## Sumber dataset

Dataset diunduh **langsung dari UCI** melalui `ucimlrepo` (tanpa Kaggle, tanpa file manual):

- CDC Diabetes Health Indicators: https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators
- Dry Bean Dataset: https://archive.ics.uci.edu/dataset/602/dry+bean+dataset

## Cara menjalankan

1. Buat dan aktifkan virtual environment:
   ```bash
   python -m venv ib-env
   ib-env\Scripts\activate        # Windows
   ```
2. Install dependensi:
   ```bash
   pip install -r requirements.txt
   ```
3. Jalankan seluruh cell berurutan di setiap notebook, atau lewat `nbconvert`:
   ```bash
   python -m nbconvert --to notebook --execute --inplace ModelANN_CDC.ipynb
   ```

## Metode dan eksperimen

- **Praproses:** split stratified 80/20, data latih penuh tanpa undersampling pada `ModelANN_CDC.ipynb` dan `ModelANN_PyTorch_CDC.ipynb`, validasi internal 10 persen dipisah sebelum standardisasi, `StandardScaler` / standardisasi manual hanya di-fit pada data latih.
- **Pelatihan CDC:** `ModelANN_CDC.ipynb` dilatih pada data penuh (`alpha=0.001`), sedangkan `ModelANN_PyTorch_CDC.ipynb` dilatih **100 epoch** di GPU (`cuda`, mini-batch `1024`, `weight_decay=0.001`); checkpoint dengan akurasi validasi terbaik yang dievaluasi pada data test untuk menghindari overfitting. Notebook Dry Bean memakai konfigurasi early stopping tersendiri.
- **Eksperimen (masing-masing notebook):**
  1. Baseline: hidden layer `(100,)`
  2. Lebih dalam: `(128, 64)`
  3. Kurang fitur: buang fitur terlemah
  4. Cut (CDC): buang semua fitur berkorelasi negatif + fitur terlemah
- **Metrik:** akurasi, precision, recall, F1, ROC-AUC, PR-AUC, dan confusion matrix. Semua perhitungan metrik di notebook PyTorch ditulis manual dengan NumPy.

## Hasil ringkas

| Notebook | Model/konfigurasi | Akurasi | F1 | ROC-AUC |
|---|---|---|---|---|
| Dry Bean (sklearn, run sebelumnya) | DB-1 Baseline (100,) | 0,9258 | 0,9366 (macro) | - |
| CDC (sklearn, 30 epoch data penuh, checkpoint validasi) | CDC-3 Kurang fitur (100,) | 0,8661 | 0,2763 | 0,8248 |
| CDC (sklearn, 30 epoch data penuh, th=0,30) | CDC-1 Baseline (100,) | 0,8308 | 0,4555 | 0,8266 |
| CDC (PyTorch GPU, 100 epoch, checkpoint validasi) | PY-2 Dalam (128, 64) | 0,8670 | 0,2293 | 0,8307 |
| CDC (PyTorch GPU, 100 epoch, th=0,30) | PY-1 Baseline (100,) | 0,8380 | 0,4606 | 0,8306 |

Riwayat per epoch untuk setiap eksperimen diekspor ke folder `hasil/`.

## Catatan

- Kelas pada dataset CDC sangat tidak seimbang (14 persen kelas positif), sehingga akurasi lebih rendah dari baseline mayoritas (86 persen) adalah konsekuensi trade-off recall yang tinggi. ROC-AUC dan PR-AUC dipakai sebagai ukuran kemampuan pemisahan yang lebih jujur.
- Angka nama kelompok/anggota di header notebook masih berupa placeholder.
