# Alfagift Customer Voice Analytics

Dashboard analisis sentimen ulasan pengguna aplikasi Alfagift untuk tim Consumer Marketing. Dashboard ini dibuat sebagai prototipe penelitian skripsi.

- **Data:** 10.520 ulasan data uji (Google Play Store, 2024–2026) beserta prediksi model.
- **Model:** XLM-R (`xlm-roberta-base`) hasil *fine-tuning*. Model dimuat dari Hugging Face sesuai `model_config.json`.
- **Menu:** Ringkasan, Analisis Sentimen, Analisis Keluhan, Consumer Marketing (Promo & Membership), Data Ulasan, Prediksi & Model, dan Informasi.

Menjalankan di komputer lokal:

```
pip install -r requirements.txt
streamlit run app.py
```
