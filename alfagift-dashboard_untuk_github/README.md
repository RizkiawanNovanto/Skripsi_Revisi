# Alfagift Customer Voice Analytics

Dashboard prototipe penelitian skripsi *Komparasi Model SVM Berbasis TF-IDF, IndoBERT, dan XLM-R untuk Klasifikasi Sentimen Ulasan Pengguna Aplikasi Alfagift* (Rizkiawan Novanto, Sistem Informasi UMN).

- Model: XLM-R (`xlm-roberta-base`) hasil *fine-tuning*, dimuat dari Hugging Face Hub (lihat `model_config.json`).
- Data: 52.597 ulasan Google Play Store Alfagift (2024–2026) beserta prediksi sentimen.
- Menu (6 grup): Ringkasan, Analisis Sentimen, Analisis Keluhan, Data Ulasan, Prediksi & Model, Informasi.

Menjalankan secara lokal:
```
pip install -r requirements.txt
streamlit run app.py
```
