# 🧠 Prediksi Risiko Gangguan Kesehatan Mental Akibat Ketergantungan Digital

Aplikasi Streamlit untuk memprediksi risiko gangguan kesehatan mental berdasarkan variabel
perilaku digital & psikologis, menggunakan model **Random Forest** (ROC-AUC ≈ 0.77 pada data uji)
dan penjelasan **Explainable AI (SHAP)**.

## 📁 Struktur Proyek

```
streamlit_app/
├── app.py                     # Aplikasi utama Streamlit
├── requirements.txt           # Dependensi Python
├── artifacts/
│   ├── model.pkl               # Model Random Forest terlatih (tuned)
│   ├── preprocessor.pkl         # ColumnTransformer (StandardScaler + OneHotEncoder)
│   ├── shap_background.pkl      # Sample data latar belakang untuk SHAP TreeExplainer
│   └── metadata.json            # Rentang nilai fitur & kategori (untuk membangun form input)
└── README.md
```

## 🚀 Menjalankan Secara Lokal

```bash
pip install -r requirements.txt
streamlit run app.py
```

Aplikasi akan terbuka otomatis di `http://localhost:8501`.

## ☁️ Deploy ke Streamlit Community Cloud (Gratis)

1. Push folder `streamlit_app/` ini ke sebuah repository GitHub (publik atau privat).
2. Buka [share.streamlit.io](https://share.streamlit.io) dan login dengan akun GitHub.
3. Klik **"New app"**, pilih repository dan branch yang sesuai.
4. Isi **Main file path** dengan `app.py`.
5. Klik **Deploy** — tunggu beberapa menit, aplikasi akan otomatis online dengan URL publik
   (format: `https://<nama-app>.streamlit.app`).

> **Catatan:** Pastikan folder `artifacts/` (berisi file `.pkl` dan `.json`) ikut ter-push ke GitHub —
> jangan dimasukkan ke `.gitignore`. Total ukuran folder ini sekitar 8 MB, aman untuk GitHub & Streamlit Cloud.

## ☁️ Deploy ke Render

1. Push folder ini ke repository GitHub.
2. Di [render.com](https://render.com), buat **New Web Service**, hubungkan ke repository.
3. Isi konfigurasi:
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
4. Deploy — Render akan memberikan URL publik otomatis.

## ⚠️ Catatan Penting

- Model dilatih pada dataset sintetis dari Kaggle (*Digital Health and Mental Wellness*),
  **bukan data klinis riil**. Aplikasi ini adalah *proof-of-concept* akademik untuk keperluan
  penelitian/skripsi, **bukan alat diagnosis medis**.
- Jika ingin mengganti model (misalnya hasil training ulang), cukup timpa file
  `artifacts/model.pkl` dan `artifacts/preprocessor.pkl` dengan versi baru — pastikan nama
  kolom fitur (`metadata.json`) tetap konsisten.
