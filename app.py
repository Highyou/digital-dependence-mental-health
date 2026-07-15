"""
Prediksi Risiko Gangguan Kesehatan Mental Akibat Ketergantungan Digital
Streamlit App - Klasifikasi Machine Learning + Explainable AI (SHAP)
"""

import json
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import shap
import joblib

# ----------------------------------------------------------------------------
# Konfigurasi halaman
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Prediksi Risiko Kesehatan Mental Digital",
    page_icon="🧠",
    layout="wide"
)

ARTIFACT_DIR = "artifacts"

# ----------------------------------------------------------------------------
# Load artefak (di-cache agar tidak reload setiap interaksi)
# ----------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load(f"{ARTIFACT_DIR}/model.pkl")
    preprocessor = joblib.load(f"{ARTIFACT_DIR}/preprocessor.pkl")
    background = joblib.load(f"{ARTIFACT_DIR}/shap_background.pkl")
    with open(f"{ARTIFACT_DIR}/metadata.json") as f:
        metadata = json.load(f)
    explainer = shap.TreeExplainer(model)
    return model, preprocessor, background, metadata, explainer


model, preprocessor, background, metadata, explainer = load_artifacts()
NUM_COLS = metadata["num_cols"]
CAT_COLS = metadata["cat_cols"]
NUM_META = metadata["numeric"]
CAT_META = metadata["categorical"]

# Label tampilan yang lebih ramah pengguna (opsional, jatuh balik ke nama kolom asli)
LABELS = {
    "age": "Usia (tahun)",
    "device_hours_per_day": "Pemakaian perangkat (jam/hari)",
    "phone_unlocks": "Jumlah unlock ponsel/hari",
    "notifications_per_day": "Jumlah notifikasi/hari",
    "social_media_mins": "Durasi media sosial (menit/hari)",
    "study_mins": "Durasi belajar/kerja (menit/hari)",
    "physical_activity_days": "Hari aktivitas fisik/minggu",
    "sleep_hours": "Durasi tidur (jam)",
    "sleep_quality": "Kualitas tidur (1-5)",
    "anxiety_score": "Skor kecemasan",
    "depression_score": "Skor depresi",
    "stress_level": "Tingkat stres",
    "happiness_score": "Skor kebahagiaan",
    "focus_score": "Skor fokus",
    "productivity_score": "Skor produktivitas",
    "digital_dependence_score": "Skor ketergantungan digital",
    "gender": "Jenis Kelamin",
    "region": "Wilayah",
    "income_level": "Tingkat Pendapatan",
    "education_level": "Tingkat Pendidikan",
    "daily_role": "Peran Harian",
    "device_type": "Jenis Perangkat",
}

# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.title("🧠 Prediksi Risiko Gangguan Kesehatan Mental Akibat Ketergantungan Digital")
st.caption(
    "Model: Random Forest (tuned) — ROC-AUC ≈ 0.77 pada data uji · "
    "Explainable AI: SHAP (TreeExplainer)"
)
st.warning(
    "⚠️ **Disclaimer:** Alat ini adalah *proof-of-concept* akademik, dilatih pada data sintetis "
    "(bukan data klinis riil) dan **bukan alat diagnosis medis**. Hasil prediksi tidak menggantikan "
    "konsultasi dengan psikolog/psikiater profesional.",
    icon="⚠️"
)

st.divider()

# ----------------------------------------------------------------------------
# Form Input
# ----------------------------------------------------------------------------
st.subheader("📋 Masukkan Data Perilaku Digital & Psikologis")

with st.form("input_form"):
    col1, col2, col3 = st.columns(3)

    input_data = {}

    demo_cols = ["age", "gender", "region", "income_level", "education_level", "daily_role", "device_type"]
    behavior_cols = ["device_hours_per_day", "phone_unlocks", "notifications_per_day",
                      "social_media_mins", "study_mins", "physical_activity_days",
                      "sleep_hours", "sleep_quality"]
    psych_cols = ["anxiety_score", "depression_score", "stress_level",
                  "happiness_score", "focus_score", "productivity_score",
                  "digital_dependence_score"]

    with col1:
        st.markdown("**👤 Demografi**")
        for c in demo_cols:
            if c in NUM_COLS:
                m = NUM_META[c]
                step = 1 if m["is_int"] else 0.1
                input_data[c] = st.number_input(
                    LABELS.get(c, c), min_value=float(m["min"]), max_value=float(m["max"]),
                    value=float(round(m["mean"])), step=float(step), key=c
                )
            else:
                input_data[c] = st.selectbox(LABELS.get(c, c), CAT_META[c], key=c)

    with col2:
        st.markdown("**📱 Perilaku Digital & Gaya Hidup**")
        for c in behavior_cols:
            m = NUM_META[c]
            step = 1 if m["is_int"] else 0.1
            input_data[c] = st.slider(
                LABELS.get(c, c), min_value=float(m["min"]), max_value=float(m["max"]),
                value=float(m["mean"]), step=float(step), key=c
            )

    with col3:
        st.markdown("**💭 Indikator Psikologis**")
        for c in psych_cols:
            m = NUM_META[c]
            step = 1 if m["is_int"] else 0.1
            input_data[c] = st.slider(
                LABELS.get(c, c), min_value=float(m["min"]), max_value=float(m["max"]),
                value=float(m["mean"]), step=float(step), key=c
            )

    threshold = st.slider(
        "Threshold klasifikasi (ambang keputusan risiko tinggi)",
        min_value=0.05, max_value=0.95, value=0.50, step=0.01,
        help="Semakin rendah threshold, semakin sensitif model mendeteksi risiko tinggi "
             "(recall naik, tapi precision turun). Default 0.5."
    )

    submitted = st.form_submit_button("🔍 Prediksi Risiko", use_container_width=True, type="primary")

# ----------------------------------------------------------------------------
# Prediksi & Penjelasan
# ----------------------------------------------------------------------------
if submitted:
    # Susun DataFrame 1 baris sesuai urutan kolom asli
    row = {c: input_data[c] for c in NUM_COLS + CAT_COLS}
    X_input_raw = pd.DataFrame([row])

    X_input = preprocessor.transform(X_input_raw)
    feat_names = metadata["feat_names_encoded"]
    X_input_df = pd.DataFrame(X_input, columns=feat_names)

    proba = model.predict_proba(X_input_df)[0, 1]
    pred_label = int(proba >= threshold)

    st.divider()
    st.subheader("📊 Hasil Prediksi")

    c1, c2 = st.columns([1, 2])
    with c1:
        if pred_label == 1:
            st.error(f"### ⚠️ Risiko TINGGI\n**Probabilitas: {proba:.1%}**")
        else:
            st.success(f"### ✅ Risiko RENDAH\n**Probabilitas: {proba:.1%}**")
        st.progress(min(max(proba, 0.0), 1.0))
        st.caption(f"Threshold yang digunakan: {threshold:.2f}")

    with c2:
        st.markdown("**Interpretasi SHAP — Kontribusi Tiap Variabel untuk Prediksi Ini**")
        shap_values_input = explainer(X_input_df)
        sv = shap_values_input[..., 1] if len(np.array(shap_values_input.values).shape) == 3 else shap_values_input

        fig, ax = plt.subplots(figsize=(8, 5))
        shap.plots.waterfall(sv[0], max_display=10, show=False)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    st.info(
        "Grafik waterfall di atas menunjukkan bagaimana tiap variabel mendorong prediksi menjauh dari "
        "nilai dasar (base value) menuju probabilitas akhir. Batang merah = mendorong risiko naik, "
        "batang biru = mendorong risiko turun.",
        icon="ℹ️"
    )

    with st.expander("Lihat data input mentah"):
        st.dataframe(X_input_raw.T.rename(columns={0: "Nilai"}))

st.divider()
st.caption(
    "Dibangun sebagai bagian dari penelitian skripsi: "
    "*Prediksi Risiko Gangguan Kesehatan Mental Akibat Ketergantungan Digital "
    "Menggunakan Algoritma Klasifikasi Machine Learning dan Explainable AI*."
)
